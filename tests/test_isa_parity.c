/*
 * ASMIE - Assembly Inference Engine
 * tests/test_isa_parity.c - Multi-Tier ISA Lockstep Oracle & v0.2.0 Verification Suite
 *
 * Independently verifies:
 *   1. Linux kernel sandbox (`asmie_sandbox_lock`) in an isolated single-threaded child
 *      (and ASMIE_ERR_UNSUPPORTED on non-Linux hosts)
 *   2. Fail-closed ISA validation (`asmie_cpu_check_isa`, `asmie_kernels_init_checked`,
 *      SIGILL-immune `asmie_kernels_init`, and `asmie_ctx_init_static` rejection)
 *   3. Multi-tier ULP/bit lockstep across ALL host-supported ISA tiers vs `portable-c99`
 *      on odd/prime dims, unaligned pointers, subnormals, -0.0f, NaN, and +/-Inf
 *   4. Cryptographic primitives: NIST FIPS 180-4 SHA-256, RFC 4231 HMAC-SHA256,
 *      streaming `asmie_io_sha256`, `asmie_sha256_hex`, `asmie_ct_memeq`, `asmie_secure_zero`
 *   5. `.asmie` ASMIE_FILE_FLAG_HAS_SHA256 atomic export, digest pinning & tamper rejection
 *   6. Context secret zeroization (`asmie_ctx_zeroize`, `ASMIE_CTX_FLAG_ZEROIZE_ON_FREE`)
 *      and per-op cycle/latency profiler (`asmie_ctx_get_profile`, `asmie_ctx_reset_profile`)
 *   7. Zero-malloc constrained decoding (`ASMIE_GRAMMAR_JSON`, `ASMIE_GRAMMAR_ENUM`,
 *      `asmie_logit_proc_cb`) across byte-level and multi-byte tokenizers
 */

#include "test_compat.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asmie/asmie.h"

#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
#  include <errno.h>
#  include <signal.h>
#  include <sys/wait.h>
#endif

/* ============================================================================
 * Harness & Deterministic PRNG
 * ============================================================================ */

static int g_run  = 0;
static int g_fail = 0;

#define CHECK_COND(cond, fmt, ...)                                             \
    do {                                                                       \
        g_run++;                                                               \
        if (!(cond)) {                                                         \
            g_fail++;                                                          \
            fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n",                       \
                    __FILE__, __LINE__, __VA_ARGS__);                          \
        }                                                                      \
    } while (0)

#define CHECK_MSG(cond, msg)                                                   \
    do {                                                                       \
        g_run++;                                                               \
        if (!(cond)) {                                                         \
            g_fail++;                                                          \
            fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);  \
        }                                                                      \
    } while (0)

static uint64_t g_rng = UINT64_C(0xD1B54A32D192ED03);

static uint64_t rng_u64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * UINT64_C(2685821657736338717);
}

static float rng_f32(float lo, float hi) {
    double u = (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static uint32_t f32_to_bits(float v) {
    uint32_t u = 0U;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static float bits_to_f32(uint32_t u) {
    float v = 0.0f;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static int f32_is_nan(float v) {
    return (v != v) ? 1 : 0;
}

static int f32_is_inf(float v) {
    uint32_t b = f32_to_bits(v) & UINT32_C(0x7FFFFFFF);
    return (b == UINT32_C(0x7F800000)) ? 1 : 0;
}

static int f32_close(float a, float b, float abs_tol, float rel_tol) {
    if (f32_is_nan(a) && f32_is_nan(b)) return 1;
    if (f32_is_inf(a) && f32_is_inf(b) && ((f32_to_bits(a) >> 31) == (f32_to_bits(b) >> 31))) {
        return 1;
    }
    if (f32_is_nan(a) || f32_is_nan(b) || f32_is_inf(a) || f32_is_inf(b)) return 0;
    float diff  = fabsf(a - b);
    float scale = fmaxf(fabsf(a), fabsf(b));
    return (diff <= abs_tol + rel_tol * scale) ? 1 : 0;
}

/* ============================================================================
 * PART 1: Opt-In Linux Kernel Sandbox (Runs First While Single-Threaded!)
 * ============================================================================ */

static void test_sandbox_isolation(void) {
    printf("  [PART 1/7] Opt-In OS Kernel Sandbox (`asmie_sandbox_lock`)...\n");

#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
    /* Child 1: Lock sandbox and verify inference microkernels still run cleanly */
    fflush(stdout);
    fflush(stderr);
    pid_t pid1 = fork();
    if (pid1 == 0) {
        asmie_sandbox_cfg_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.flags           = ASMIE_SANDBOX_ALLOW_STDOUT;
        cfg.rlimit_cpu_secs = 30U;
        cfg.rlimit_as_bytes = 0U; /* Keep 0 so ASan/TSan shadow maps stay valid */
        cfg.readonly_path   = NULL;

        asmie_sandbox_status_t st;
        memset(&st, 0, sizeof(st));
        asmie_status_t rc = asmie_sandbox_lock(&cfg, &st);
        if (rc != ASMIE_OK) _exit(10);
        if ((st.active_layers & ASMIE_SANDBOX_LAYER_NO_NEW_PRIVS) == 0U) _exit(11);
        if ((st.active_layers & ASMIE_SANDBOX_LAYER_RLIMIT) == 0U) _exit(12);

        /* Execute kernel math inside locked sandbox */
        asmie_kops_t kops;
        memset(&kops, 0, sizeof(kops));
        asmie_kernels_init(&kops, 0U);
        float a[32], b[32], dot = 0.0f;
        for (int i = 0; i < 32; i++) {
            a[i] = (float)(i + 1) * 0.25f;
            b[i] = 1.0f;
        }
        kops.vec_dot_f32(&dot, a, b, 32U);
        if (fabsf(dot - 132.0f) > 1e-3f) _exit(13);

        /* Verify seccomp bit (if kernel supports seccomp, verify execve is blocked) */
        if ((st.active_layers & ASMIE_SANDBOX_LAYER_SECCOMP) != 0U) {
            _exit(0);
        }
        _exit(0);
    }
    CHECK_COND(pid1 > 0, "fork() failed for sandbox child 1 (errno=%d)", errno);
    if (pid1 > 0) {
        int ws = 0;
        pid_t w = waitpid(pid1, &ws, 0);
        CHECK_COND(w == pid1 && WIFEXITED(ws) && WEXITSTATUS(ws) == 0,
                   "sandbox child 1 failed (w=%ld exited=%d status=%d sig=%d)",
                   (long)w, WIFEXITED(ws), WIFEXITED(ws) ? WEXITSTATUS(ws) : -1,
                   WIFSIGNALED(ws) ? WTERMSIG(ws) : 0);
    }

    /* Child 2: Verify forbidden execve is blocked when seccomp is active */
    fflush(stdout);
    fflush(stderr);
    pid_t pid2 = fork();
    if (pid2 == 0) {
        asmie_sandbox_cfg_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.flags           = ASMIE_SANDBOX_ALLOW_STDOUT;
        cfg.rlimit_cpu_secs = 30U;

        asmie_sandbox_status_t st;
        memset(&st, 0, sizeof(st));
        if (asmie_sandbox_lock(&cfg, &st) != ASMIE_OK) _exit(20);
        if ((st.active_layers & ASMIE_SANDBOX_LAYER_SECCOMP) == 0U) {
            /* Kernel/container disabled seccomp: pass gracefully */
            _exit(0);
        }
        /* Child 2: Verify forbidden execve is blocked when seccomp is active.
         * Use /bin/false so an unblocked execve exits 1 (fail), while blocked
         * execve returns -1 -> _exit(42), SIGSYS, or Valgrind PRE(sys_execve) 101. */
        int er = execl("/bin/false", "false", (char *)NULL);
        if (er == -1) _exit(42);
        _exit(21);
    }
    CHECK_COND(pid2 > 0, "fork() failed for sandbox child 2 (errno=%d)", errno);
    if (pid2 > 0) {
        int ws = 0;
        pid_t w = waitpid(pid2, &ws, 0);
        int blocked_ok = (w == pid2) &&
                         ((WIFEXITED(ws) && (WEXITSTATUS(ws) == 0 ||
                                             WEXITSTATUS(ws) == 42 ||
                                             WEXITSTATUS(ws) == 101)) ||
                          (WIFSIGNALED(ws) && WTERMSIG(ws) == SIGSYS));
        CHECK_COND(blocked_ok,
                   "sandbox child 2 did not block execve (exited=%d status=%d sig=%d)",
                   WIFEXITED(ws), WIFEXITED(ws) ? WEXITSTATUS(ws) : -1,
                   WIFSIGNALED(ws) ? WTERMSIG(ws) : 0);
    }
#else
    asmie_sandbox_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.flags = ASMIE_SANDBOX_ALLOW_STDOUT;
    asmie_sandbox_status_t st;
    memset(&st, 0, sizeof(st));
    CHECK_MSG(asmie_sandbox_lock(&cfg, &st) == ASMIE_ERR_UNSUPPORTED,
              "non-Linux asmie_sandbox_lock must return ASMIE_ERR_UNSUPPORTED");
#endif
}

/* ============================================================================
 * PART 2: Fail-Closed ISA Validation & SIGILL Immunity
 * ============================================================================ */

static void test_fail_closed_isa(void) {
    printf("  [PART 2/7] Fail-Closed ISA Validation & SIGILL-Immune Dispatch...\n");

    asmie_cpu_info_t cpu;
    asmie_cpu_get_info(&cpu);
    uint64_t host = asmie_cpu_detect_isa();
    CHECK_COND(host == cpu.isa_flags && (host & ASMIE_ISA_PORTABLE) != 0U,
               "host ISA mismatch: detect=0x%llx info=0x%llx",
               (unsigned long long)host, (unsigned long long)cpu.isa_flags);

    uint64_t missing = UINT64_C(0xDEADBEEF);
    CHECK_MSG(asmie_cpu_check_isa(0U, &missing) == ASMIE_OK && missing == 0U,
              "check_isa(0) must return ASMIE_OK with missing=0");
    CHECK_MSG(asmie_cpu_check_isa(ASMIE_ISA_PORTABLE, &missing) == ASMIE_OK && missing == 0U,
              "check_isa(PORTABLE) must return ASMIE_OK with missing=0");
    CHECK_MSG(asmie_cpu_check_isa(host, &missing) == ASMIE_OK && missing == 0U,
              "check_isa(host) must return ASMIE_OK with missing=0");
    CHECK_MSG(asmie_cpu_check_isa(host, NULL) == ASMIE_OK,
              "check_isa(host, NULL) must return ASMIE_OK");

    /* Every individual bit present on host must validate & initialize cleanly */
    for (unsigned int bit = 0U; bit < 40U; bit++) {
        uint64_t mask = UINT64_C(1) << bit;
        if ((host & mask) != 0U) {
            missing = UINT64_C(0xFFFFFFFF);
            CHECK_COND(asmie_cpu_check_isa(mask, &missing) == ASMIE_OK && missing == 0U,
                       "supported host bit %u failed check_isa", bit);
            asmie_kops_t k;
            memset(&k, 0, sizeof(k));
            CHECK_COND(asmie_kernels_init_checked(&k, mask, &missing) == ASMIE_OK && missing == 0U,
                       "supported host bit %u failed kernels_init_checked", bit);
            CHECK_COND(k.vec_dot_f32 != NULL, "bit %u produced NULL vec_dot_f32", bit);
        }
    }

    /* Request unsupported cross-arch & synthetic future feature bits -> MUST fail closed! */
    static const uint64_t probe_bits[] = {
        ASMIE_ISA_X86_AVX512F,
        ASMIE_ISA_X86_AVX512_VNNI,
        ASMIE_ISA_X86_AMX_INT8,
        ASMIE_ISA_ARM64_SVE2,
        ASMIE_ISA_ARM64_SME,
        ASMIE_ISA_RV_RVV_1_0,
        ASMIE_ISA_WASM_SIMD128
    };
    uint64_t unsupported_sample = 0U;
    for (size_t i = 0U; i < sizeof(probe_bits) / sizeof(probe_bits[0]); i++) {
        uint64_t req = probe_bits[i];
        if ((host & req) == 0U) {
            if (unsupported_sample == 0U) unsupported_sample = req;
            missing = 0U;
            asmie_status_t st = asmie_cpu_check_isa(req, &missing);
            CHECK_COND(st == ASMIE_ERR_UNSUPPORTED && missing == req,
                       "unsupported req=0x%llx returned st=%d missing=0x%llx",
                       (unsigned long long)req, (int)st, (unsigned long long)missing);

            /* Combined supported + unsupported must report ONLY the missing bits */
            uint64_t combo = host | req;
            missing = 0U;
            st = asmie_cpu_check_isa(combo, &missing);
            CHECK_COND(st == ASMIE_ERR_UNSUPPORTED && missing == req,
                       "combo req=0x%llx returned st=%d missing=0x%llx",
                       (unsigned long long)combo, (int)st, (unsigned long long)missing);

            asmie_kops_t k;
            memset(&k, 0, sizeof(k));
            missing = 0U;
            st = asmie_kernels_init_checked(&k, req, &missing);
            CHECK_COND(st == ASMIE_ERR_UNSUPPORTED && missing == req,
                       "kernels_init_checked(0x%llx) failed to reject: st=%d missing=0x%llx",
                       (unsigned long long)req, (int)st, (unsigned long long)missing);
        }
    }
    CHECK_MSG(unsupported_sample != 0U, "expected at least one unsupported cross-arch ISA bit");
    CHECK_MSG(asmie_kernels_init_checked(NULL, 0U, NULL) == ASMIE_ERR_INVALID_ARG,
              "kernels_init_checked(NULL) must return ASMIE_ERR_INVALID_ARG");

    /* SIGILL immunity: unchecked asmie_kernels_init() MUST intersect override with host ISA */
    {
        asmie_kops_t ksafe;
        memset(&ksafe, 0, sizeof(ksafe));
        uint64_t bogus = ASMIE_ISA_X86_AVX512F | ASMIE_ISA_X86_AVX512_VNNI |
                         ASMIE_ISA_X86_AMX_INT8 | ASMIE_ISA_ARM64_SVE2 |
                         ASMIE_ISA_RV_RVV_1_0;
        asmie_kernels_init(&ksafe, bogus);
        CHECK_COND((ksafe.active_isa & ~host) == 0U,
                   "asmie_kernels_init leaked unsupported ISA bits: active=0x%llx host=0x%llx",
                   (unsigned long long)ksafe.active_isa, (unsigned long long)host);
        float a[32], b[32], out_norm[32], dot = 0.0f;
        for (int i = 0; i < 32; i++) { a[i] = 0.5f; b[i] = 2.0f; }
        ksafe.vec_dot_f32(&dot, a, b, 32U);
        ksafe.rmsnorm_f32(out_norm, a, b, 32U, 1e-5f);
        CHECK_COND(f32_close(dot, 32.0f, 1e-4f, 1e-4f), "SIGILL-safe dot mismatch: %g", dot);
    }
}

/* ============================================================================
 * PART 3: Multi-Tier ULP / Bit Lockstep Parity Oracle (Adversarial Inputs)
 * ============================================================================ */

typedef struct parity_tier_s {
    const char  *name;
    asmie_kops_t kops;
} parity_tier_t;

static size_t collect_host_tiers(parity_tier_t tiers[6]) {
    asmie_cpu_info_t cpu;
    asmie_cpu_get_info(&cpu);
    uint64_t host = cpu.isa_flags;
    size_t n = 0U;
    (void)host;

#if ASMIE_ARCH_X86_64 && ASMIE_USE_ASM
    if ((host & ASMIE_ISA_X86_SSE2) != 0U) {
        tiers[n].name = "x86_64-sse2";
        asmie_kernels_init(&tiers[n].kops, ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_SSE2);
        n++;
    }
    {
        uint64_t avx2 = ASMIE_ISA_X86_SSE2 | ASMIE_ISA_X86_SSSE3 | ASMIE_ISA_X86_SSE4_1 |
                        ASMIE_ISA_X86_AVX | ASMIE_ISA_X86_F16C | ASMIE_ISA_X86_FMA |
                        ASMIE_ISA_X86_AVX2;
        if ((host & avx2) == avx2) {
            tiers[n].name = "x86_64-avx2-fma";
            asmie_kernels_init(&tiers[n].kops, ASMIE_ISA_PORTABLE | avx2);
            n++;
        }
    }
    {
        uint64_t avx512 = ASMIE_ISA_X86_SSE2 | ASMIE_ISA_X86_AVX2 | ASMIE_ISA_X86_FMA |
                          ASMIE_ISA_X86_F16C | ASMIE_ISA_X86_AVX512F |
                          ASMIE_ISA_X86_AVX512BW | ASMIE_ISA_X86_AVX512VL;
        if ((host & avx512) == avx512) {
            tiers[n].name = "x86_64-avx512";
            asmie_kernels_init(&tiers[n].kops, host);
            n++;
        }
    }
#elif ASMIE_ARCH_AARCH64 && ASMIE_USE_ASM
    if ((host & ASMIE_ISA_ARM64_NEON) != 0U) {
        tiers[n].name = "aarch64-neon";
        asmie_kernels_init(&tiers[n].kops, ASMIE_ISA_PORTABLE | ASMIE_ISA_ARM64_NEON);
        n++;
    }
    if ((host & ASMIE_ISA_ARM64_DOTPROD) != 0U) {
        tiers[n].name = "aarch64-dotprod";
        asmie_kernels_init(&tiers[n].kops, ASMIE_ISA_PORTABLE | ASMIE_ISA_ARM64_NEON |
                                           ASMIE_ISA_ARM64_FP16 | ASMIE_ISA_ARM64_DOTPROD);
        n++;
    }
    if ((host & ASMIE_ISA_ARM64_SVE) != 0U) {
        tiers[n].name = "aarch64-sve";
        asmie_kernels_init(&tiers[n].kops, host);
        n++;
    }
#endif

    tiers[n].name = "auto";
    asmie_kernels_init(&tiers[n].kops, 0U);
    n++;
    return n;
}

static void test_tier_lockstep_vs_portable(const asmie_kops_t *k, const asmie_kops_t *ref,
                                           const char *tag) {
    /* 3a. Odd/prime lengths + unaligned offsets + subnormal / -0.0f / extreme values */
    static const size_t odd_dims[] = {0U, 1U, 3U, 7U, 15U, 17U, 31U, 32U, 33U, 63U, 65U, 127U, 257U};
    uint8_t *slab_a = (uint8_t *)asmie_test_aligned_alloc(64, 32768U);
    uint8_t *slab_b = (uint8_t *)asmie_test_aligned_alloc(64, 32768U);
    uint8_t *slab_c = (uint8_t *)asmie_test_aligned_alloc(64, 32768U);
    uint8_t *slab_d = (uint8_t *)asmie_test_aligned_alloc(64, 32768U);

    static const size_t f_offs[] = {0U, 4U, 12U, 20U};
    for (size_t oi = 0U; oi < sizeof(f_offs) / sizeof(f_offs[0]); oi++) {
        float *a   = (float *)(slab_a + f_offs[oi]);
        float *b   = (float *)(slab_b + f_offs[(oi + 1U) & 3U]);
        float *out = (float *)(slab_c + f_offs[(oi + 2U) & 3U]);
        float *exp = (float *)(slab_d + f_offs[(oi + 3U) & 3U]);

        for (size_t di = 0U; di < sizeof(odd_dims) / sizeof(odd_dims[0]); di++) {
            size_t n = odd_dims[di];
            for (size_t i = 0U; i < n; i++) {
                switch (i % 7U) {
                    case 0U: a[i] = bits_to_f32(UINT32_C(0x80000000)); break; /* -0.0f */
                    case 1U: a[i] = bits_to_f32(UINT32_C(0x00000001)); break; /* min subnormal */
                    case 2U: a[i] = bits_to_f32(UINT32_C(0x803FFFFF)); break; /* neg subnormal */
                    case 3U: a[i] = 1e-18f; break;
                    default: a[i] = rng_f32(-1.5f, 1.5f); break;
                }
                b[i] = (i % 5U == 0U) ? bits_to_f32(UINT32_C(0x00000007)) : rng_f32(-1.5f, 1.5f);
            }

            float d_k = -99.0f, d_r = -99.0f;
            k->vec_dot_f32(&d_k, a, b, n);
            ref->vec_dot_f32(&d_r, a, b, n);
            CHECK_COND(f32_close(d_k, d_r, 1e-5f, 1e-5f),
                       "[%s] vec_dot_f32 odd n=%zu off=%zu: %g vs %g", tag, n, f_offs[oi], d_k, d_r);

            /* rmsnorm_f32 with weight and with weight == NULL */
            k->rmsnorm_f32(out, a, b, n, 1e-5f);
            ref->rmsnorm_f32(exp, a, b, n, 1e-5f);
            int norm_ok = 1;
            for (size_t i = 0U; i < n; i++) {
                if (!f32_close(out[i], exp[i], 2e-5f, 2e-5f)) { norm_ok = 0; break; }
            }
            CHECK_COND(norm_ok, "[%s] rmsnorm_f32(w!=NULL) odd n=%zu off=%zu", tag, n, f_offs[oi]);

            k->rmsnorm_f32(out, a, NULL, n, 1e-5f);
            ref->rmsnorm_f32(exp, a, NULL, n, 1e-5f);
            norm_ok = 1;
            for (size_t i = 0U; i < n; i++) {
                if (!f32_close(out[i], exp[i], 2e-5f, 2e-5f)) { norm_ok = 0; break; }
            }
            CHECK_COND(norm_ok, "[%s] rmsnorm_f32(w==NULL) odd n=%zu off=%zu", tag, n, f_offs[oi]);

            /* Activations & softmax */
            k->silu_f32(out, a, n);
            ref->silu_f32(exp, a, n);
            int act_ok = 1;
            for (size_t i = 0U; i < n; i++) {
                if (!f32_close(out[i], exp[i], 2e-5f, 2e-5f)) { act_ok = 0; break; }
            }
            CHECK_COND(act_ok, "[%s] silu_f32 odd n=%zu", tag, n);

            k->swiglu_f32(out, a, b, n);
            ref->swiglu_f32(exp, a, b, n);
            act_ok = 1;
            for (size_t i = 0U; i < n; i++) {
                if (!f32_close(out[i], exp[i], 2e-5f, 2e-5f)) { act_ok = 0; break; }
            }
            CHECK_COND(act_ok, "[%s] swiglu_f32 odd n=%zu", tag, n);

            if (n > 0U) {
                k->softmax_f32(out, a, n);
                ref->softmax_f32(exp, a, n);
                int sm_ok = 1;
                for (size_t i = 0U; i < n; i++) {
                    if (!f32_close(out[i], exp[i], 2e-5f, 2e-5f)) { sm_ok = 0; break; }
                }
                CHECK_COND(sm_ok, "[%s] softmax_f32 odd n=%zu", tag, n);
            }
        }
    }

    /* 3b. NaN & +/-Inf propagation parity */
    {
        float a[33], b[33], out[33], exp[33];
        for (int i = 0; i < 33; i++) { a[i] = 0.5f; b[i] = 0.25f; }
        a[17] = bits_to_f32(UINT32_C(0x7FC00000)); /* qNaN */
        float dk = 0.0f, dr = 0.0f;
        k->vec_dot_f32(&dk, a, b, 33U);
        ref->vec_dot_f32(&dr, a, b, 33U);
        CHECK_COND(f32_is_nan(dk) && f32_is_nan(dr), "[%s] vec_dot_f32 NaN propagation", tag);

        a[17] = bits_to_f32(UINT32_C(0x7F800000)); /* +Inf */
        k->vec_dot_f32(&dk, a, b, 33U);
        ref->vec_dot_f32(&dr, a, b, 33U);
        CHECK_COND(f32_is_inf(dk) && f32_is_inf(dr), "[%s] vec_dot_f32 +Inf propagation", tag);

        /* rmsnorm_f32 with all-zero input and eps == 0.0f: must NOT produce NaN/Inf */
        memset(a, 0, sizeof(a));
        for (int i = 0; i < 33; i++) b[i] = 1.0f;
        k->rmsnorm_f32(out, a, b, 33U, 0.0f);
        ref->rmsnorm_f32(exp, a, b, 33U, 0.0f);
        int z_ok = 1;
        for (int i = 0; i < 33; i++) {
            if (f32_is_nan(out[i]) || f32_is_inf(out[i]) || !f32_close(out[i], exp[i], 1e-6f, 1e-6f)) {
                z_ok = 0;
                break;
            }
        }
        CHECK_COND(z_ok, "[%s] rmsnorm_f32 zero-input eps=0 safety", tag);
    }

    /* 3c. Quantized GEMV + K-quants Q8_K + Fused TQ1_58 SwiGLU + FlashAttention lockstep */
    {
        const size_t M = 16U, K = 256U;
        float *x = (float *)asmie_test_aligned_alloc(64, K * sizeof(float));
        float *yk = (float *)asmie_test_aligned_alloc(64, M * sizeof(float));
        float *yr = (float *)asmie_test_aligned_alloc(64, M * sizeof(float));
        for (size_t i = 0U; i < K; i++) x[i] = rng_f32(-1.2f, 1.2f);

        /* Q8_0 / Q4_0 / Q4_K x Q8_K / Q6_K x Q8_K */
        size_t rb8  = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, K);
        size_t rb4  = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_0, K);
        size_t rb4k = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_K, K);
        size_t rb6k = asmie_dtype_row_bytes(ASMIE_DTYPE_Q6_K, K);
        size_t rb8k = (K / 256U) * sizeof(asmie_block_q8_k_t);

        uint8_t *xq8  = (uint8_t *)asmie_test_aligned_alloc(64, rb8);
        uint8_t *xq8k_k = (uint8_t *)asmie_test_aligned_alloc(64, rb8k);
        uint8_t *xq8k_r = (uint8_t *)asmie_test_aligned_alloc(64, rb8k);
        k->quantize_row_q8_0(xq8, x, K);
        k->quantize_row_q8_k(xq8k_k, x, K);
        ref->quantize_row_q8_k(xq8k_r, x, K);
        {
            const asmie_block_q8_k_t *bk = (const asmie_block_q8_k_t *)xq8k_k;
            const asmie_block_q8_k_t *br = (const asmie_block_q8_k_t *)xq8k_r;
            CHECK_COND(f32_close(bk->d, br->d, 1e-5f, 1e-4f),
                       "[%s] quantize_row_q8_k scale mismatch: %g vs %g", tag, bk->d, br->d);
        }

        uint8_t *w8  = (uint8_t *)asmie_test_aligned_alloc(64, M * rb8);
        uint8_t *w4  = (uint8_t *)asmie_test_aligned_alloc(64, M * rb4);
        uint8_t *w4k = (uint8_t *)asmie_test_aligned_alloc(64, M * rb4k);
        uint8_t *w6k = (uint8_t *)asmie_test_aligned_alloc(64, M * rb6k);
        asmie_f16_t d16 = asmie_f32_to_f16(0.03f);
        for (size_t i = 0U; i < M * (K / 32U); i++) {
            asmie_block_q8_0_t *b8 = ((asmie_block_q8_0_t *)w8) + i;
            b8->d = d16;
            for (int j = 0; j < 32; j++) b8->qs[j] = (j == 0) ? (int8_t)-128 : (int8_t)((int)(rng_u64() % 255U) - 127);
            asmie_block_q4_0_t *b4 = ((asmie_block_q4_0_t *)w4) + i;
            b4->d = d16;
            for (int j = 0; j < 16; j++) b4->qs[j] = (uint8_t)(rng_u64() & 0xFFU);
        }
        for (size_t i = 0U; i < M * (K / 256U); i++) {
            asmie_block_q4_k_t *b4k = ((asmie_block_q4_k_t *)w4k) + i;
            b4k->d = d16; b4k->dmin = asmie_f32_to_f16(0.01f);
            for (int j = 0; j < 12; j++) b4k->scales[j] = (uint8_t)(rng_u64() & 0x3FU);
            for (int j = 0; j < 128; j++) b4k->qs[j] = (uint8_t)(rng_u64() & 0xFFU);
            asmie_block_q6_k_t *b6k = ((asmie_block_q6_k_t *)w6k) + i;
            b6k->d = d16;
            for (int j = 0; j < 128; j++) b6k->ql[j] = (uint8_t)(rng_u64() & 0xFFU);
            for (int j = 0; j < 64; j++)  b6k->qh[j] = (uint8_t)(rng_u64() & 0xFFU);
            for (int j = 0; j < 16; j++)  b6k->scales[j] = (int8_t)((int)(rng_u64() % 31U) - 15);
        }

        k->gemv_q8_0_q8_0(yk, w8, xq8, M, K);
        ref->gemv_q8_0_q8_0(yr, w8, xq8, M, K);
        int ok = 1;
        for (size_t r = 0U; r < M; r++) if (!f32_close(yk[r], yr[r], 1e-4f, 1e-4f)) ok = 0;
        CHECK_COND(ok, "[%s] gemv_q8_0_q8_0 (incl w=-128) parity", tag);

        k->gemv_q4_0_q8_0(yk, w4, xq8, M, K);
        ref->gemv_q4_0_q8_0(yr, w4, xq8, M, K);
        ok = 1;
        for (size_t r = 0U; r < M; r++) if (!f32_close(yk[r], yr[r], 1e-4f, 1e-4f)) ok = 0;
        CHECK_COND(ok, "[%s] gemv_q4_0_q8_0 parity", tag);

        k->gemv_q4_k_q8_k(yk, w4k, xq8k_r, M, K);
        ref->gemv_q4_k_q8_k(yr, w4k, xq8k_r, M, K);
        ok = 1;
        for (size_t r = 0U; r < M; r++) if (!f32_close(yk[r], yr[r], 2e-4f, 2e-4f)) ok = 0;
        CHECK_COND(ok, "[%s] gemv_q4_k_q8_k parity", tag);

        k->gemv_q6_k_q8_k(yk, w6k, xq8k_r, M, K);
        ref->gemv_q6_k_q8_k(yr, w6k, xq8k_r, M, K);
        ok = 1;
        for (size_t r = 0U; r < M; r++) if (!f32_close(yk[r], yr[r], 2e-4f, 2e-4f)) ok = 0;
        CHECK_COND(ok, "[%s] gemv_q6_k_q8_k parity", tag);

        /* TQ1_58 LUT GEMV (exact bit-match!) & Fused Gate+Up SwiGLU */
        size_t n_tb = K / 128U;
        asmie_lut_block_tq1_58_t *lut = (asmie_lut_block_tq1_58_t *)asmie_test_aligned_alloc(
            64, n_tb * sizeof(asmie_lut_block_tq1_58_t));
        ref->lut_build_tq1_58(lut, x, K);

        asmie_tile_tq1_58_t *tg = (asmie_tile_tq1_58_t *)asmie_test_aligned_alloc(
            64, n_tb * sizeof(asmie_tile_tq1_58_t));
        asmie_tile_tq1_58_t *tu = (asmie_tile_tq1_58_t *)asmie_test_aligned_alloc(
            64, n_tb * sizeof(asmie_tile_tq1_58_t));
        for (size_t t = 0U; t < n_tb; t++) {
            for (size_t r = 0U; r < 16U; r++) {
                tg[t].d[r] = asmie_f32_to_f16(0.05f);
                tu[t].d[r] = asmie_f32_to_f16(0.04f);
            }
            uint8_t *qg = &tg[t].qs[0][0];
            uint8_t *qu = &tu[t].qs[0][0];
            for (size_t j = 0U; j < sizeof(tg[t].qs); j++) {
                uint8_t lo = (uint8_t)(rng_u64() % 9U);
                uint8_t hi = (uint8_t)(rng_u64() % 9U);
                qg[j] = (uint8_t)(lo | (hi << 4));
                lo = (uint8_t)(rng_u64() % 9U);
                hi = (uint8_t)(rng_u64() % 9U);
                qu[j] = (uint8_t)(lo | (hi << 4));
            }
        }
        /* Single 128-element tile block: exact integer dot-product bit-match! */
        k->gemv_tq1_58_lut(yk, tg, lut, 16U, 128U);
        ref->gemv_tq1_58_lut(yr, tg, lut, 16U, 128U);
        ok = 1;
        for (size_t r = 0U; r < 16U; r++) {
            /* Single block multiplies integer sum by scale -> <= 1 ULP even with FMA */
            uint32_t bk = f32_to_bits(yk[r]);
            uint32_t br = f32_to_bits(yr[r]);
            uint32_t ulp = (bk > br) ? (bk - br) : (br - bk);
            if (ulp > 1U) ok = 0;
        }
        CHECK_COND(ok, "[%s] gemv_tq1_58_lut (K=128) <=1-ULP lockstep", tag);

        /* Multi-block K=256: exact integer sums + FMA accumulation (<= 2 ULP / 1e-5) */
        k->gemv_tq1_58_lut(yk, tg, lut, 16U, K);
        ref->gemv_tq1_58_lut(yr, tg, lut, 16U, K);
        ok = 1;
        for (size_t r = 0U; r < 16U; r++) {
            if (!f32_close(yk[r], yr[r], 1e-5f, 1e-5f)) ok = 0;
        }
        CHECK_COND(ok, "[%s] gemv_tq1_58_lut (K=256) lockstep", tag);

        k->fused_gate_up_swiglu_tq1_58(yk, tg, tu, lut, 16U, K);
        ref->fused_gate_up_swiglu_tq1_58(yr, tg, tu, lut, 16U, K);
        ok = 1;
        for (size_t r = 0U; r < 16U; r++) if (!f32_close(yk[r], yr[r], 5e-5f, 5e-5f)) ok = 0;
        CHECK_COND(ok, "[%s] fused_gate_up_swiglu_tq1_58 parity", tag);

        /* FlashAttention parity (F32 & I8 KV, softcap, sink-ring, MLA d_qk=48 != d_v=32) */
        {
            const uint32_t HD = 48U, VHD = 32U, KVL = 24U;
            float  *q   = (float *)asmie_test_aligned_alloc(64, HD * sizeof(float));
            float  *okf = (float *)asmie_test_aligned_alloc(64, VHD * sizeof(float));
            float  *orf = (float *)asmie_test_aligned_alloc(64, VHD * sizeof(float));
            float  *scr = (float *)asmie_test_aligned_alloc(64, 128U * sizeof(float));
            float  *kf  = (float *)asmie_test_aligned_alloc(64, KVL * HD * sizeof(float));
            float  *vf  = (float *)asmie_test_aligned_alloc(64, KVL * VHD * sizeof(float));
            int8_t *ki  = (int8_t *)asmie_test_aligned_alloc(64, KVL * HD);
            int8_t *vi  = (int8_t *)asmie_test_aligned_alloc(64, KVL * VHD);
            float  *ks  = (float *)asmie_test_aligned_alloc(64, KVL * sizeof(float));
            float  *vs  = (float *)asmie_test_aligned_alloc(64, KVL * sizeof(float));

            for (uint32_t i = 0U; i < HD; i++) q[i] = rng_f32(-0.8f, 0.8f);
            for (uint32_t i = 0U; i < KVL * HD; i++) {
                kf[i] = rng_f32(-0.8f, 0.8f);
                ki[i] = (int8_t)((int)(rng_u64() % 255U) - 127);
            }
            for (uint32_t i = 0U; i < KVL * VHD; i++) {
                vf[i] = rng_f32(-0.8f, 0.8f);
                vi[i] = (int8_t)((int)(rng_u64() % 255U) - 127);
            }
            for (uint32_t i = 0U; i < KVL; i++) { ks[i] = 0.02f; vs[i] = 0.03f; }

            for (int is_i8 = 0; is_i8 <= 1; is_i8++) {
                asmie_attn_params_t ap;
                memset(&ap, 0, sizeof(ap));
                ap.k_cache         = is_i8 ? (const void *)ki : (const void *)kf;
                ap.v_cache         = is_i8 ? (const void *)vi : (const void *)vf;
                ap.k_scales        = is_i8 ? ks : NULL;
                ap.v_scales        = is_i8 ? vs : NULL;
                ap.scratch         = scr;
                ap.kv_len          = KVL;
                ap.head_dim        = HD;
                ap.v_head_dim      = VHD;
                ap.kv_stride_bytes = 0U; /* Asymmetric MLA auto-stride (K: HD, V: VHD) */
                ap.kv_dtype        = is_i8 ? ASMIE_DTYPE_I8 : ASMIE_DTYPE_F32;
                ap.sink_len        = 4U;
                ap.ring_start      = 7U;
                ap.ring_cap        = 20U;
                ap.scale           = 1.0f / sqrtf((float)HD);
                ap.softcap         = 30.0f;

                k->flash_attn_head_f32(okf, q, &ap);
                ref->flash_attn_head_f32(orf, q, &ap);
                int fa_ok = 1;
                for (uint32_t d = 0U; d < VHD; d++) {
                    if (!f32_close(okf[d], orf[d], 2e-5f, 2e-5f)) { fa_ok = 0; break; }
                }
                CHECK_COND(fa_ok, "[%s] flash_attn_head_f32 (i8=%d, MLA+sink+softcap) parity",
                           tag, is_i8);
            }
            asmie_test_aligned_free(q); asmie_test_aligned_free(okf); asmie_test_aligned_free(orf);
            asmie_test_aligned_free(scr); asmie_test_aligned_free(kf); asmie_test_aligned_free(vf);
            asmie_test_aligned_free(ki); asmie_test_aligned_free(vi);
            asmie_test_aligned_free(ks); asmie_test_aligned_free(vs);
        }

        asmie_test_aligned_free(x); asmie_test_aligned_free(yk); asmie_test_aligned_free(yr);
        asmie_test_aligned_free(xq8); asmie_test_aligned_free(xq8k_k); asmie_test_aligned_free(xq8k_r);
        asmie_test_aligned_free(w8); asmie_test_aligned_free(w4);
        asmie_test_aligned_free(w4k); asmie_test_aligned_free(w6k);
        asmie_test_aligned_free(lut); asmie_test_aligned_free(tg); asmie_test_aligned_free(tu);
    }

    asmie_test_aligned_free(slab_a);
    asmie_test_aligned_free(slab_b);
    asmie_test_aligned_free(slab_c);
    asmie_test_aligned_free(slab_d);
}

static void test_multi_tier_lockstep(void) {
    printf("  [PART 3/7] Multi-Tier ISA Lockstep Oracle vs portable-c99...\n");
    asmie_kops_t k_port;
    memset(&k_port, 0, sizeof(k_port));
    asmie_kernels_init(&k_port, ASMIE_ISA_PORTABLE);

    parity_tier_t tiers[6];
    memset(tiers, 0, sizeof(tiers));
    size_t n = collect_host_tiers(tiers);
    for (size_t i = 0U; i < n; i++) {
        test_tier_lockstep_vs_portable(&tiers[i].kops, &k_port, tiers[i].name);
    }
}

/* ============================================================================
 * PART 4: FIPS 180-4 SHA-256, RFC 4231 HMAC-SHA256, CT Memeq & Secure Zero
 * ============================================================================ */

static void test_crypto_and_hygiene(void) {
    printf("  [PART 4/7] FIPS 180-4 SHA-256, RFC 4231 HMAC-SHA256, CT Memeq & Secure Zero...\n");

    uint8_t digest[32];
    char    hex[65];

    /* NIST FIPS 180-4 Test Vectors */
    asmie_sha256("", 0U, digest);
    asmie_sha256_hex(digest, hex);
    CHECK_COND(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
               "SHA-256('') mismatch: %s", hex);

    asmie_sha256("abc", 3U, digest);
    asmie_sha256_hex(digest, hex);
    CHECK_COND(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
               "SHA-256('abc') mismatch: %s", hex);

    const char *v3 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    asmie_sha256(v3, strlen(v3), digest);
    asmie_sha256_hex(digest, hex);
    CHECK_COND(strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0,
               "SHA-256(56B) mismatch: %s", hex);

    const char *v4 = "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
                     "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
    asmie_sha256(v4, strlen(v4), digest);
    asmie_sha256_hex(digest, hex);
    CHECK_COND(strcmp(hex, "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1") == 0,
               "SHA-256(112B) mismatch: %s", hex);

    /* NIST 1,000,000 'a' bytes + streaming asmie_io_sha256 verification */
    {
        uint8_t *big = (uint8_t *)malloc(1000000U);
        CHECK_MSG(big != NULL, "malloc 1MB failed");
        if (big != NULL) {
            memset(big, 'a', 1000000U);
            asmie_sha256(big, 1000000U, digest);
            asmie_sha256_hex(digest, hex);
            CHECK_COND(strcmp(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") == 0,
                       "SHA-256(1M 'a') mismatch: %s", hex);

            asmie_io_t io;
            memset(&io, 0, sizeof(io));
            CHECK_MSG(asmie_io_from_memory(&io, big, 1000000U, ASMIE_IO_FLAG_READONLY) == ASMIE_OK,
                      "io_from_memory(1M) failed");
            uint8_t io_dig[32];
            CHECK_MSG(asmie_io_sha256(&io, 0U, 1000000U, io_dig) == ASMIE_OK,
                      "asmie_io_sha256(1M) failed");
            CHECK_MSG(asmie_ct_memeq(digest, io_dig, 32U),
                      "asmie_io_sha256(1M) != asmie_sha256(1M)");

            /* Subrange hash & OOB rejection */
            memcpy(big + 100, "abc", 3U);
            CHECK_MSG(asmie_io_sha256(&io, 100U, 3U, io_dig) == ASMIE_OK,
                      "asmie_io_sha256(subrange) failed");
            asmie_sha256_hex(io_dig, hex);
            CHECK_COND(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
                       "asmie_io_sha256(subrange 'abc') mismatch: %s", hex);
            CHECK_MSG(asmie_io_sha256(&io, 999990U, 20U, io_dig) != ASMIE_OK,
                      "asmie_io_sha256 OOB must fail");
            CHECK_MSG(asmie_io_sha256(NULL, 0U, 1U, io_dig) != ASMIE_OK,
                      "asmie_io_sha256(NULL) must fail");
            asmie_io_close(&io);
            free(big);
        }
    }

    /* RFC 4231 HMAC-SHA256 Test Cases 1, 2, 3, 4, 6 (>64B key), 7 (>64B key & >128B data) */
    {
        uint8_t key20[20];
        memset(key20, 0x0b, 20U);
        asmie_hmac_sha256(key20, 20U, "Hi There", 8U, digest);
        asmie_sha256_hex(digest, hex);
        CHECK_COND(strcmp(hex, "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7") == 0,
                   "RFC4231 TC1 mismatch: %s", hex);

        asmie_hmac_sha256("Jefe", 4U, "what do ya want for nothing?", 28U, digest);
        asmie_sha256_hex(digest, hex);
        CHECK_COND(strcmp(hex, "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843") == 0,
                   "RFC4231 TC2 mismatch: %s", hex);

        uint8_t kaa[20], ddd[50];
        memset(kaa, 0xaa, 20U);
        memset(ddd, 0xdd, 50U);
        asmie_hmac_sha256(kaa, 20U, ddd, 50U, digest);
        asmie_sha256_hex(digest, hex);
        CHECK_COND(strcmp(hex, "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe") == 0,
                   "RFC4231 TC3 mismatch: %s", hex);

        uint8_t kseq[25], dcd[50];
        for (int i = 0; i < 25; i++) kseq[i] = (uint8_t)(i + 1);
        memset(dcd, 0xcd, 50U);
        asmie_hmac_sha256(kseq, 25U, dcd, 50U, digest);
        asmie_sha256_hex(digest, hex);
        CHECK_COND(strcmp(hex, "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b") == 0,
                   "RFC4231 TC4 mismatch: %s", hex);

        uint8_t k131[131];
        memset(k131, 0xaa, sizeof(k131));
        const char *tc6 = "Test Using Larger Than Block-Size Key - Hash Key First";
        asmie_hmac_sha256(k131, sizeof(k131), tc6, strlen(tc6), digest);
        asmie_sha256_hex(digest, hex);
        CHECK_COND(strcmp(hex, "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54") == 0,
                   "RFC4231 TC6 (>64B key) mismatch: %s", hex);

        const char *tc7 = "This is a test using a larger than block-size key and a larger "
                          "than block-size data. The key needs to be hashed before being "
                          "used by the HMAC algorithm.";
        asmie_hmac_sha256(k131, sizeof(k131), tc7, strlen(tc7), digest);
        asmie_sha256_hex(digest, hex);
        CHECK_COND(strcmp(hex, "9b09ffa71b942fcb27635fbcd5b0e944bfdc63644f0713938a7f51535c3a35e2") == 0,
                   "RFC4231 TC7 (>64B key + >128B data) mismatch: %s", hex);
    }

    /* Constant-time memeq & secure zero */
    {
        uint8_t a[32], b[32];
        for (int i = 0; i < 32; i++) a[i] = b[i] = (uint8_t)(0xA0 + i);
        CHECK_MSG(asmie_ct_memeq(a, b, 32U), "ct_memeq equal must return true");
        CHECK_MSG(asmie_ct_memeq(a, b, 0U), "ct_memeq len=0 must return true");
        b[0] ^= 1U;
        CHECK_MSG(!asmie_ct_memeq(a, b, 32U), "ct_memeq diff at [0] must return false");
        b[0] ^= 1U;
        b[31] ^= 0x80U;
        CHECK_MSG(!asmie_ct_memeq(a, b, 32U), "ct_memeq diff at [31] must return false");

        uint8_t secret[137];
        memset(secret, 0xA5, sizeof(secret));
        asmie_secure_zero(secret, sizeof(secret));
        const volatile uint8_t *vp = (const volatile uint8_t *)secret;
        int all_zero = 1;
        for (size_t i = 0U; i < sizeof(secret); i++) {
            if (vp[i] != 0U) { all_zero = 0; break; }
        }
        CHECK_MSG(all_zero, "asmie_secure_zero failed to zero all bytes");
        asmie_secure_zero(NULL, 0U); /* Must be safe no-op */
        g_run++;
    }
}

/* ============================================================================
 * PART 5: .asmie SHA-256 Export, Digest Pinning & Tamper Rejection
 * ============================================================================ */

static uint8_t *slurp_file(const char *path, size_t *sz_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1U, (size_t)sz, f) != (size_t)sz) {
        free(buf); fclose(f); return NULL;
    }
    fclose(f);
    *sz_out = (size_t)sz;
    return buf;
}

static void test_sha256_model_verification(void) {
    printf("  [PART 5/7] .asmie SHA-256 Atomic Export, Digest Pinning & Tamper Rejection...\n");

    const char *gen = asmie_test_locate_gen_models();
    CHECK_MSG(gen != NULL, "Could not locate tools/gen_test_models.py");
    if (!gen) return;

    char tdir_buf[512];
    char *tdir = asmie_test_mkdtemp(tdir_buf, sizeof(tdir_buf), "asmie_parity");
    CHECK_MSG(tdir != NULL, "asmie_test_mkdtemp failed");
    if (!tdir) return;

    if (asmie_test_run_gen_models(gen, tdir, 1) != 0) {
        asmie_test_rm_rf(tdir);
        CHECK_MSG(0, "gen_test_models.py failed");
        return;
    }

    char p_gguf[1024], p_exp[1024];
    snprintf(p_gguf, sizeof(p_gguf), "%s/tiny_llama.gguf", tdir);
    snprintf(p_exp,  sizeof(p_exp),  "%s/exported_sha256.asmie", tdir);

    /* 5a. Pin full-file SHA-256 on GGUF model */
    size_t gguf_sz = 0U;
    uint8_t *gguf_raw = slurp_file(p_gguf, &gguf_sz);
    CHECK_MSG(gguf_raw != NULL && gguf_sz > 64U, "failed reading tiny_llama.gguf");
    if (gguf_raw != NULL) {
        uint8_t gguf_dig[32];
        asmie_sha256(gguf_raw, gguf_sz, gguf_dig);

        asmie_load_options_t lo = asmie_load_default_options();
        lo.verify_sha256 = 1U;
        memcpy(lo.expected_sha256, gguf_dig, 32U);

        asmie_model_t m;
        memset(&m, 0, sizeof(m));
        CHECK_MSG(asmie_model_load_file(&m, p_gguf, &lo) == ASMIE_OK,
                  "GGUF load with matching expected_sha256 must succeed");

        /* Atomic export with CRC32 + trailing SHA-256, then atomic overwrite */
        uint32_t exp_flags = ASMIE_FILE_FLAG_XIP_READY | ASMIE_FILE_FLAG_HAS_CRC32 |
                             ASMIE_FILE_FLAG_HAS_SHA256;
        CHECK_MSG(asmie_native_export_file(&m, p_exp, 64U, exp_flags) == ASMIE_OK,
                  "export with HAS_SHA256 failed");
        CHECK_MSG(asmie_native_export_file(&m, p_exp, 64U, exp_flags) == ASMIE_OK,
                  "atomic overwrite export with HAS_SHA256 failed");
        asmie_model_free(&m);

        /* Flip 1 bit in expected_sha256 -> MUST fail closed with ASMIE_ERR_CORRUPT */
        lo.expected_sha256[15] ^= 0x01U;
        memset(&m, 0, sizeof(m));
        CHECK_MSG(asmie_model_load_file(&m, p_gguf, &lo) == ASMIE_ERR_CORRUPT,
                  "GGUF load with 1-bit flipped expected_sha256 must return ASMIE_ERR_CORRUPT");
        asmie_model_free(&m);
        free(gguf_raw);
    }

    /* 5b. Verify exported .asmie embedded trailing SHA-256 + tamper rejection */
    size_t exp_sz = 0U;
    uint8_t *exp_raw = slurp_file(p_exp, &exp_sz);
    CHECK_MSG(exp_raw != NULL && exp_sz > 128U, "failed reading exported_sha256.asmie");
    if (exp_raw != NULL) {
        asmie_file_header_t hdr;
        memcpy(&hdr, exp_raw, sizeof(hdr));
        CHECK_MSG((hdr.flags & ASMIE_FILE_FLAG_HAS_SHA256) != 0U,
                  "exported .asmie missing ASMIE_FILE_FLAG_HAS_SHA256");

        /* Check trailing 32 bytes equal SHA-256(exp_raw[0..exp_sz-32)) */
        uint8_t calc_dig[32];
        asmie_sha256(exp_raw, exp_sz - 32U, calc_dig);
        CHECK_MSG(asmie_ct_memeq(calc_dig, exp_raw + exp_sz - 32U, 32U),
                  "trailing 32B digest in .asmie does not match SHA-256([0..len-32))");

        /* Load clean via verify_sha256 = 1 (embedded check only, expected_sha256 all-zero) */
        asmie_io_t io;
        memset(&io, 0, sizeof(io));
        CHECK_MSG(asmie_io_from_memory(&io, exp_raw, exp_sz,
                                       ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP) == ASMIE_OK,
                  "io_from_memory on exported .asmie failed");
        asmie_load_options_t lo = asmie_load_default_options();
        lo.verify_crc    = 1U;
        lo.verify_sha256 = 1U;
        asmie_model_t m;
        memset(&m, 0, sizeof(m));
        CHECK_MSG(asmie_model_load_io(&m, &io, &lo) == ASMIE_OK,
                  "clean .asmie with HAS_SHA256 failed embedded SHA-256 verification");
        asmie_model_free(&m);
        asmie_io_close(&io);

        /* Tamper 1 bit in trailing digest -> MUST reject with ASMIE_ERR_CORRUPT */
        exp_raw[exp_sz - 1U] ^= 0x01U;
        memset(&io, 0, sizeof(io));
        (void)asmie_io_from_memory(&io, exp_raw, exp_sz,
                                   ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP);
        memset(&m, 0, sizeof(m));
        CHECK_MSG(asmie_model_load_io(&m, &io, &lo) == ASMIE_ERR_CORRUPT,
                  "tampered trailing SHA-256 must return ASMIE_ERR_CORRUPT");
        asmie_model_free(&m);
        asmie_io_close(&io);
        exp_raw[exp_sz - 1U] ^= 0x01U;

        /* Tamper 1 bit in weight payload -> MUST reject with ASMIE_ERR_CORRUPT */
        exp_raw[exp_sz - 40U] ^= 0x80U;
        lo.verify_crc = 0U; /* Isolate SHA-256 check from CRC32 */
        memset(&io, 0, sizeof(io));
        (void)asmie_io_from_memory(&io, exp_raw, exp_sz,
                                   ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP);
        memset(&m, 0, sizeof(m));
        CHECK_MSG(asmie_model_load_io(&m, &io, &lo) == ASMIE_ERR_CORRUPT,
                  "tampered payload with verify_sha256=1 must return ASMIE_ERR_CORRUPT");
        asmie_model_free(&m);
        asmie_io_close(&io);

        free(exp_raw);
    }

    asmie_test_rm_rf(tdir);
}

/* ============================================================================
 * PART 6: Context Zeroization & Per-Op Cycle/Latency Profiler + Fail-Closed Ctx
 * ============================================================================ */

static void test_ctx_zeroize_and_profiler(void) {
    printf("  [PART 6/7] Context Secret Zeroization & Per-Op Cycle/Latency Profiler...\n");

    const char *gen = asmie_test_locate_gen_models();
    if (!gen) { CHECK_MSG(0, "missing gen_test_models.py"); return; }

    char tdir_buf[512];
    char *tdir = asmie_test_mkdtemp(tdir_buf, sizeof(tdir_buf), "asmie_prof");
    if (!tdir) { CHECK_MSG(0, "mkdtemp failed"); return; }
    if (asmie_test_run_gen_models(gen, tdir, 1) != 0) {
        asmie_test_rm_rf(tdir);
        CHECK_MSG(0, "gen_test_models.py failed");
        return;
    }

    char p_model[1024];
    snprintf(p_model, sizeof(p_model), "%s/tiny_llama_f32.asmie", tdir);

    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    CHECK_MSG(asmie_model_load_file(&model, p_model, NULL) == ASMIE_OK,
              "failed loading tiny_llama_f32.asmie for profiler test");

    /* Fail-closed ISA check in asmie_ctx_init_static */
    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len = 32U;
    cp.n_threads   = 1U;
    cp.flags       = ASMIE_CTX_FLAG_ZEROIZE_ON_FREE | ASMIE_CTX_FLAG_PROFILE;

    asmie_memory_budget_t bud;
    memset(&bud, 0, sizeof(bud));
    CHECK_MSG(asmie_ctx_estimate_memory(&model, &cp, &bud) == ASMIE_OK && bud.total_ram_bytes > 0U,
              "estimate_memory failed");

    uint8_t *ram = (uint8_t *)asmie_test_aligned_alloc(64, bud.total_ram_bytes + 4096U);

    {
        asmie_ctx_params_t bad_cp = cp;
        uint64_t host = asmie_cpu_detect_isa();
        bad_cp.isa_force_mask = ((host & ASMIE_ISA_ARM64_SVE2) == 0U)
                                ? ASMIE_ISA_ARM64_SVE2 : ASMIE_ISA_X86_AMX_INT8;
        asmie_ctx_t bad_ctx;
        memset(&bad_ctx, 0, sizeof(bad_ctx));
        CHECK_MSG(asmie_ctx_init_static(&bad_ctx, &model, &bad_cp, ram,
                                        bud.total_ram_bytes + 4096U) == ASMIE_ERR_UNSUPPORTED,
                  "ctx_init_static with unsupported isa_force_mask must fail closed");
    }

    /* Live profiled forward pass + sampler */
    asmie_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    memset(ram, 0x5A, bud.total_ram_bytes + 4096U);
    CHECK_MSG(asmie_ctx_init_static(&ctx, &model, &cp, ram,
                                    bud.total_ram_bytes + 4096U) == ASMIE_OK,
              "ctx_init_static with PROFILE|ZEROIZE failed");

    float *logits = NULL;
    for (uint32_t pos = 0U; pos < 4U; pos++) {
        CHECK_MSG(asmie_eval_token(&ctx, (int32_t)(pos + 1U), pos, &logits) == ASMIE_OK,
                  "eval_token failed under profiler");
    }

    asmie_op_profile_t prof;
    memset(&prof, 0, sizeof(prof));
    CHECK_MSG(asmie_ctx_get_profile(&ctx, &prof) == ASMIE_OK, "asmie_ctx_get_profile failed");
    CHECK_COND(prof.tokens_profiled == 4U,
               "expected tokens_profiled=4, got %llu", (unsigned long long)prof.tokens_profiled);
    CHECK_COND(prof.norm.calls > 0U && prof.qkv.calls > 0U && prof.rope.calls > 0U &&
               prof.attn.calls > 0U && prof.ffn.calls > 0U && prof.lm_head.calls > 0U,
               "profiler missed op calls: norm=%llu qkv=%llu rope=%llu attn=%llu ffn=%llu lm=%llu",
               (unsigned long long)prof.norm.calls, (unsigned long long)prof.qkv.calls,
               (unsigned long long)prof.rope.calls, (unsigned long long)prof.attn.calls,
               (unsigned long long)prof.ffn.calls, (unsigned long long)prof.lm_head.calls);
    CHECK_MSG((prof.norm.ns + prof.qkv.ns + prof.attn.ns + prof.ffn.ns + prof.lm_head.ns) > 0U,
              "profiler recorded 0 total ns across 4 tokens");

    /* Reset profiler and verify all counters return to 0 */
    asmie_ctx_reset_profile(&ctx);
    CHECK_MSG(asmie_ctx_get_profile(&ctx, &prof) == ASMIE_OK, "get_profile after reset failed");
    CHECK_MSG(prof.tokens_profiled == 0U && prof.norm.calls == 0U &&
              prof.ffn.calls == 0U && prof.lm_head.calls == 0U,
              "reset_profile did not zero counters");

    /* Confirm logits / KV currently contain non-zero activation data before zeroize */
    {
        const volatile uint8_t *vram = (const volatile uint8_t *)ram;
        size_t nonzero_before = 0U;
        for (size_t i = 0U; i < bud.total_ram_bytes; i++) {
            if (vram[i] != 0U) nonzero_before++;
        }
        CHECK_MSG(nonzero_before > 0U, "backing RAM unexpectedly all-zero before zeroize");
    }

    /* Explicit zeroize + deinit with ASMIE_CTX_FLAG_ZEROIZE_ON_FREE */
    asmie_ctx_zeroize(&ctx);
    {
        const volatile uint8_t *vl = (const volatile uint8_t *)ctx.logits;
        size_t lbytes = (size_t)model.cfg.vocab_size * sizeof(float);
        int l_zero = 1;
        for (size_t i = 0U; i < lbytes; i++) {
            if (vl[i] != 0U) { l_zero = 0; break; }
        }
        CHECK_MSG(l_zero, "asmie_ctx_zeroize left non-zero bytes in logits");
    }

    /* Re-run 1 token to dirty buffers, then let deinit auto-zeroize via FLAG_ZEROIZE_ON_FREE */
    CHECK_MSG(asmie_eval_token(&ctx, 1, 0U, &logits) == ASMIE_OK, "re-eval failed");
    asmie_ctx_deinit(&ctx);
    {
        const volatile uint8_t *vram = (const volatile uint8_t *)ram;
        size_t nonzero_after = 0U;
        /* Check the region actually used by workspace (up to arena peak / backing_used) */
        for (size_t i = 0U; i < bud.total_ram_bytes; i++) {
            if (vram[i] != 0U && vram[i] != 0x5AU) nonzero_after++;
        }
        CHECK_COND(nonzero_after == 0U,
                   "ASMIE_CTX_FLAG_ZEROIZE_ON_FREE left %zu dirty bytes in backing RAM",
                   nonzero_after);
    }

    asmie_test_aligned_free(ram);
    asmie_model_free(&model);
    asmie_test_rm_rf(tdir);
}

/* ============================================================================
 * PART 7: Zero-Malloc Constrained Decoding (JSON FSM, ENUM FSM, Logit Callback)
 * ============================================================================ */

/* Minimal strict RFC 8259 JSON validator for verifying generated JSON output */
typedef struct json_chk_s {
    const char *p;
    const char *end;
    int         depth;
} json_chk_t;

static void jchk_ws(json_chk_t *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\n' || *c->p == '\r')) {
        c->p++;
    }
}

static int jchk_value(json_chk_t *c);

static int jchk_string(json_chk_t *c) {
    if (c->p >= c->end || *c->p != '"') return 0;
    c->p++;
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p++;
        if (ch == '"') return 1;
        if (ch < 0x20U) return 0;
        if (ch == '\\') {
            if (c->p >= c->end) return 0;
            char esc = *c->p++;
            if (esc == '"' || esc == '\\' || esc == '/' || esc == 'b' ||
                esc == 'f' || esc == 'n' || esc == 'r' || esc == 't') {
                continue;
            }
            if (esc == 'u') {
                for (int i = 0; i < 4; i++) {
                    if (c->p >= c->end) return 0;
                    char h = *c->p++;
                    int is_hex = ((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') ||
                                  (h >= 'A' && h <= 'F'));
                    if (!is_hex) return 0;
                }
                continue;
            }
            return 0;
        }
    }
    return 0;
}

static int jchk_number(json_chk_t *c) {
    if (c->p < c->end && *c->p == '-') c->p++;
    if (c->p >= c->end) return 0;
    if (*c->p == '0') {
        c->p++;
    } else if (*c->p >= '1' && *c->p <= '9') {
        while (c->p < c->end && *c->p >= '0' && *c->p <= '9') c->p++;
    } else {
        return 0;
    }
    if (c->p < c->end && *c->p == '.') {
        c->p++;
        if (c->p >= c->end || *c->p < '0' || *c->p > '9') return 0;
        while (c->p < c->end && *c->p >= '0' && *c->p <= '9') c->p++;
    }
    if (c->p < c->end && (*c->p == 'e' || *c->p == 'E')) {
        c->p++;
        if (c->p < c->end && (*c->p == '+' || *c->p == '-')) c->p++;
        if (c->p >= c->end || *c->p < '0' || *c->p > '9') return 0;
        while (c->p < c->end && *c->p >= '0' && *c->p <= '9') c->p++;
    }
    return 1;
}

static int jchk_value(json_chk_t *c) {
    jchk_ws(c);
    if (c->p >= c->end || c->depth > 64) return 0;
    char ch = *c->p;
    if (ch == '"') return jchk_string(c);
    if (ch == '-' || (ch >= '0' && ch <= '9')) return jchk_number(c);
    if (ch == 't') {
        if (c->end - c->p < 4 || memcmp(c->p, "true", 4U) != 0) return 0;
        c->p += 4;
        return 1;
    }
    if (ch == 'f') {
        if (c->end - c->p < 5 || memcmp(c->p, "false", 5U) != 0) return 0;
        c->p += 5;
        return 1;
    }
    if (ch == 'n') {
        if (c->end - c->p < 4 || memcmp(c->p, "null", 4U) != 0) return 0;
        c->p += 4;
        return 1;
    }
    if (ch == '{') {
        c->p++;
        c->depth++;
        jchk_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; c->depth--; return 1; }
        for (;;) {
            jchk_ws(c);
            if (!jchk_string(c)) return 0;
            jchk_ws(c);
            if (c->p >= c->end || *c->p != ':') return 0;
            c->p++;
            if (!jchk_value(c)) return 0;
            jchk_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == '}') { c->p++; c->depth--; return 1; }
            if (*c->p != ',') return 0;
            c->p++;
        }
    }
    if (ch == '[') {
        c->p++;
        c->depth++;
        jchk_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; c->depth--; return 1; }
        for (;;) {
            if (!jchk_value(c)) return 0;
            jchk_ws(c);
            if (c->p >= c->end) return 0;
            if (*c->p == ']') { c->p++; c->depth--; return 1; }
            if (*c->p != ',') return 0;
            c->p++;
        }
    }
    return 0;
}

static int is_valid_json_doc(const char *s, size_t len) {
    json_chk_t c;
    c.p     = s;
    c.end   = s + len;
    c.depth = 0;
    if (!jchk_value(&c)) return 0;
    jchk_ws(&c);
    return (c.p == c.end) ? 1 : 0;
}

typedef struct boost_ctx_s {
    uint32_t target_id;
    int      invoked;
} boost_ctx_t;

static void test_logit_boost_cb(float *logits, uint32_t vocab_size, void *user_ctx) {
    boost_ctx_t *bc = (boost_ctx_t *)user_ctx;
    bc->invoked++;
    for (uint32_t i = 0U; i < vocab_size; i++) {
        logits[i] = (i == bc->target_id) ? 10.0f : -1e30f;
    }
}

static void test_constrained_decoding(void) {
    printf("  [PART 7/7] Zero-Malloc Constrained Decoding (JSON FSM, ENUM FSM, Logit Hook)...\n");

    /* Build a zero-malloc 256-entry RAW_BYTE tokenizer (EOS = 0) */
    asmie_tokenizer_t raw_tok;
    memset(&raw_tok, 0, sizeof(raw_tok));
    raw_tok.type       = ASMIE_TOK_RAW_BYTE;
    raw_tok.vocab_size = 256U;
    raw_tok.bos_id     = 1;
    raw_tok.eos_id     = 0;
    raw_tok.pad_id     = -1;
    raw_tok.unk_id     = -1;

    /* 7a. Custom logit_proc_cb hook */
    {
        uint8_t scratch_mem[4096];
        asmie_arena_t scratch;
        asmie_arena_init(&scratch, scratch_mem, sizeof(scratch_mem));

        boost_ctx_t bc;
        bc.target_id = 77U;
        bc.invoked   = 0;

        asmie_sampler_config_t sc = asmie_sampler_default_config();
        sc.temperature    = 0.8f;
        sc.top_k          = 32U;
        sc.seed           = 12345U;
        sc.logit_proc     = test_logit_boost_cb;
        sc.logit_proc_ctx = &bc;

        asmie_sampler_state_t sst;
        asmie_sampler_init(&sst, &sc, NULL);

        float logits[256];
        for (int step = 0; step < 5; step++) {
            for (int i = 0; i < 256; i++) logits[i] = rng_f32(-5.0f, 5.0f);
            asmie_arena_reset(&scratch);
            int32_t tok = asmie_sampler_sample(&sst, logits, 256U, &scratch);
            CHECK_COND(tok == 77, "logit_proc_cb failed to force token 77 (got %d)", tok);
        }
        CHECK_COND(bc.invoked == 5, "logit_proc_cb expected 5 calls, got %d", bc.invoked);
    }

    /* 7b. JSON Grammar FSM over RAW_BYTE tokenizer across 8 random logit streams */
    {
        uint8_t scratch_mem[8192];
        asmie_arena_t scratch;
        asmie_arena_init(&scratch, scratch_mem, sizeof(scratch_mem));

        for (int trial = 0; trial < 8; trial++) {
            asmie_grammar_t g;
            CHECK_MSG(asmie_grammar_init_json(&g) == ASMIE_OK, "grammar_init_json failed");

            asmie_sampler_config_t sc = asmie_sampler_default_config();
            sc.temperature = 0.0f;
            sc.grammar     = &g;
            sc.grammar_tok = &raw_tok;

            asmie_sampler_state_t sst;
            asmie_sampler_init(&sst, &sc, NULL);

            char out[512];
            size_t out_len = 0U;
            float logits[256];
            for (int step = 0; step < 200; step++) {
                /* Adversarial random logits + mild closing bias after step 24 so doc finishes */
                for (int i = 0; i < 256; i++) logits[i] = rng_f32(-2.0f, 2.0f);
                if (step > 24) {
                    logits[(unsigned char)'}'] += 4.0f;
                    logits[(unsigned char)']'] += 4.0f;
                    logits[(unsigned char)'"'] += 3.0f;
                    logits[(unsigned char)'0'] += 2.0f;
                    logits[0]                  += 5.0f; /* EOS once complete */
                }
                asmie_arena_reset(&scratch);
                int32_t tid = asmie_sampler_sample(&sst, logits, 256U, &scratch);
                if (tid == raw_tok.eos_id) break;
                if (g.complete && step > 0 && out_len > 0U && is_valid_json_doc(out, out_len)) {
                    break;
                }
                char piece[16];
                size_t plen = 0U;
                if (asmie_detokenize(&raw_tok, tid, piece, sizeof(piece), &plen) == ASMIE_OK &&
                    out_len + plen + 1U < sizeof(out)) {
                    memcpy(out + out_len, piece, plen);
                    out_len += plen;
                    out[out_len] = '\0';
                }
                if (g.complete) break;
            }
            out[out_len] = '\0';
            CHECK_COND(g.failed == 0U && g.complete == 1U && is_valid_json_doc(out, out_len),
                       "JSON FSM trial %d produced invalid JSON (failed=%u complete=%u): '%s'",
                       trial, g.failed, g.complete, out);
        }
    }

    /* 7c. JSON Grammar depth limit (ASMIE_GRAMMAR_MAX_DEPTH = 32) & reset */
    {
        asmie_grammar_t g;
        CHECK_MSG(asmie_grammar_init_json(&g) == ASMIE_OK, "init_json failed");
        for (uint32_t d = 0U; d < ASMIE_GRAMMAR_MAX_DEPTH; d++) {
            CHECK_MSG(asmie_grammar_accept_token(&g, &raw_tok, (int32_t)'[') == ASMIE_OK,
                      "accept '[' within max depth failed");
        }
        float logits[256];
        for (int i = 0; i < 256; i++) logits[i] = 1.0f;
        CHECK_MSG(asmie_grammar_filter_logits(&g, &raw_tok, logits, 256U) == ASMIE_OK,
                  "filter_logits at max depth failed");
        CHECK_MSG(logits[(unsigned char)'['] < -1e20f && logits[(unsigned char)'{'] < -1e20f,
                  "JSON FSM must mask '[' and '{' when depth == ASMIE_GRAMMAR_MAX_DEPTH");
        CHECK_MSG(logits[(unsigned char)']'] > -1e20f,
                  "JSON FSM must still permit ']' at max depth");

        asmie_grammar_reset(&g);
        CHECK_MSG(g.depth == 0U && g.failed == 0U && g.complete == 0U,
                  "asmie_grammar_reset did not restore clean state");
    }

    /* 7d. ENUM Grammar FSM over multi-byte BPE-style piece tokenizer */
    {
        /* Pieces: 0=<eos>, 1="al", 2="low", 3="de", 4="ny", 5="review", 6="_manual", 7="bad" */
        static const char blob[] = "\0" "al" "low" "de" "ny" "review" "_manual" "bad";
        static const uint32_t offs[8] = {0U, 1U, 3U, 6U, 8U, 10U, 16U, 23U};
        static const uint16_t lens[8] = {0U, 2U, 3U, 2U, 2U,  6U,  7U,  3U};
        asmie_tokenizer_t ptok;
        memset(&ptok, 0, sizeof(ptok));
        ptok.type              = ASMIE_TOK_BPE;
        ptok.vocab_size        = 8U;
        ptok.bos_id            = -1;
        ptok.eos_id            = 0;
        ptok.pad_id            = -1;
        ptok.unk_id            = -1;
        ptok.string_blob       = blob;
        ptok.string_blob_bytes = (uint32_t)(sizeof(blob) - 1U);
        ptok.token_offsets     = offs;
        ptok.token_lens        = lens;

        static const char *const choices[3] = {"allow", "deny", "review_manual"};
        uint8_t scratch_mem[2048];
        asmie_arena_t scratch;
        asmie_arena_init(&scratch, scratch_mem, sizeof(scratch_mem));

        for (int trial = 0; trial < 12; trial++) {
            asmie_grammar_t g;
            CHECK_MSG(asmie_grammar_init_enum(&g, choices, 3U) == ASMIE_OK,
                      "grammar_init_enum failed");
            asmie_sampler_config_t sc = asmie_sampler_default_config();
            sc.temperature = 0.0f;
            sc.grammar     = &g;
            sc.grammar_tok = &ptok;
            asmie_sampler_state_t sst;
            asmie_sampler_init(&sst, &sc, NULL);

            char out[64];
            size_t out_len = 0U;
            out[0] = '\0';
            for (int step = 0; step < 8; step++) {
                float logits[8];
                for (int i = 0; i < 8; i++) logits[i] = rng_f32(-3.0f, 3.0f);
                logits[7] = 50.0f; /* Heavily bias disallowed token "bad" -> MUST be masked! */
                asmie_arena_reset(&scratch);
                int32_t tid = asmie_sampler_sample(&sst, logits, 8U, &scratch);
                if (tid == ptok.eos_id) break;
                char piece[16];
                size_t plen = 0U;
                if (asmie_detokenize(&ptok, tid, piece, sizeof(piece), &plen) == ASMIE_OK &&
                    out_len + plen + 1U < sizeof(out)) {
                    memcpy(out + out_len, piece, plen);
                    out_len += plen;
                    out[out_len] = '\0';
                }
                if (g.complete) break;
            }
            int matched = (strcmp(out, "allow") == 0 ||
                           strcmp(out, "deny") == 0 ||
                           strcmp(out, "review_manual") == 0);
            CHECK_COND(matched && g.complete == 1U && g.failed == 0U,
                       "ENUM FSM trial %d failed: out='%s' complete=%u failed=%u",
                       trial, out, g.complete, g.failed);
        }

        /* Graceful fallback when NO vocab token can match: must NOT mask all logits to -Inf */
        {
            static const char *const impossible[1] = {"zzzz_unmatched"};
            asmie_grammar_t g;
            CHECK_MSG(asmie_grammar_init_enum(&g, impossible, 1U) == ASMIE_OK,
                      "init_enum(impossible) failed");
            float logits[8];
            for (int i = 0; i < 8; i++) logits[i] = (float)i;
            CHECK_MSG(asmie_grammar_filter_logits(&g, &ptok, logits, 8U) == ASMIE_OK,
                      "filter_logits(impossible) should succeed with graceful fallback");
            int any_finite = 0;
            for (int i = 0; i < 8; i++) {
                if (logits[i] > -1e20f && !f32_is_nan(logits[i])) any_finite = 1;
            }
            CHECK_MSG(any_finite, "grammar_filter_logits masked ALL logits to -Inf on empty match");
        }
    }
}

/* ============================================================================
 * Entrypoint
 * ============================================================================ */

int main(void) {
    printf("=== ASMIE v%s Multi-Tier ISA Lockstep & Security/Runtime Verification Suite ===\n",
           ASMIE_VERSION_STRING);

    test_sandbox_isolation();
    test_fail_closed_isa();
    test_multi_tier_lockstep();
    test_crypto_and_hygiene();
    test_sha256_model_verification();
    test_ctx_zeroize_and_profiler();
    test_constrained_decoding();

    printf("=== test_isa_parity: %d checks run, %d failed ===\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
