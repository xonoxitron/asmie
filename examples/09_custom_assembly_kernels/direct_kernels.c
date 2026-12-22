/*
 * ASMIE - Assembly Inference Engine
 * Example 09: Direct Multi-ISA Assembly Tensor & Math Kernel Engine (Zero LLM!)
 *
 * Shows how to embed ASMIE purely as a standalone high-performance assembly
 * numerical library — initializing BOTH `ASMIE_ISA_PORTABLE` and native CPU
 * assembly vtables (`asmie_kops_t`), verifying numerical accuracy, and measuring
 * real wall-clock speedups across 6 flagship microkernels:
 *   1. `gemv_tq1_58_lut`          (BitNet 1.58-bit T-MAC register-LUT, 0 multiplies!)
 *   2. `gemv_q4_k_q8_k`           (GGML Q4_K x Q8_K super-block GEMV)
 *   3. `gemm_tiled_f32`           (Register-tiled prefill GEMM C = A * B^T)
 *   4. `rmsnorm_quant_q8_0`       (Fused single-pass RMSNorm + Q8_0 quantization)
 *   5. `fused_gate_up_swiglu_f32` (Fused dual-projection Gate+Up SwiGLU)
 *   6. `flash_attn_head_f32`      (Online-tiled FlashAttention head over KV cache)
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/09_custom_assembly_kernels/direct_kernels.c build/native/libasmie.a \
 *       -lm -lpthread -o build/native/examples/direct_kernels
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Portable ISO C99 64-byte aligned allocator (zero POSIX/C11 dependency) */
typedef struct aligned_buf_s {
    void *raw;
    void *ptr;
} aligned_buf_t;

static aligned_buf_t alloc_aligned64(size_t bytes) {
    aligned_buf_t b;
    size_t sz = (bytes == 0U) ? 64U : bytes;
    b.raw = calloc(1U, sz + 64U);
    if (!b.raw) {
        fprintf(stderr, "Error: out of memory allocating %zu bytes\n", sz);
        exit(1);
    }
    uintptr_t addr = ((uintptr_t)b.raw + 63U) & ~(uintptr_t)63U;
    b.ptr = (void *)addr;
    return b;
}

static void free_aligned64(aligned_buf_t *b) {
    if (b && b->raw) {
        free(b->raw);
        b->raw = NULL;
        b->ptr = NULL;
    }
}

/* Deterministic SplitMix64 PRNG */
static uint64_t g_rng = UINT64_C(0xA51E00092026);

static uint64_t rng_next(void) {
    g_rng += UINT64_C(0x9E3779B97F4A7C15);
    uint64_t z = g_rng;
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static float rng_f32(float lo, float hi) {
    double u = (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0);
    return lo + (float)(u * (double)(hi - lo));
}

static int rng_int(int lo, int hi) {
    return lo + (int)(rng_next() % (uint64_t)(hi - lo + 1));
}

static float max_abs_err(const float *a, const float *b, size_t n) {
    float md = 0.0f;
    size_t i;
    for (i = 0U; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            return (float)HUGE_VAL;
        }
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

static int parse_u32(const char *s, uint32_t *out) {
    char *end = NULL;
    unsigned long long val;
    if (!s || s[0] == '\0' || s[0] == '-') {
        return 0;
    }
    errno = 0;
    val = strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || val > (unsigned long long)UINT32_MAX) {
        return 0;
    }
    *out = (uint32_t)val;
    return 1;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 09: Direct Standalone Assembly Math/Tensor Kernel Engine\n\n"
        "Usage: %s [options]\n\n"
        "Options:\n"
        "  --iters <N>    Benchmark iterations per kernel (default: 100)\n"
        "  -h, --help     Show this help message\n",
        prog);
}

static void print_row(const char *name, const char *dims, float err,
                      double ref_us, double asm_us, int pass) {
    double speedup = (asm_us > 0.0) ? (ref_us / asm_us) : 1.0;
    printf("%-26s | %-15s | %9.2e | %9.2f | %9.2f | %6.2fx | %s\n",
           name, dims, (double)err, ref_us, asm_us, speedup, pass ? "PASS" : "FAIL");
}

int main(int argc, char **argv) {
    uint32_t iters = 100U;
    int      arg_i;

    for (arg_i = 1; arg_i < argc; arg_i++) {
        const char *a = argv[arg_i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if (strcmp(a, "--iters") == 0 && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &iters) || iters == 0U) {
                fprintf(stderr, "Error: invalid --iters\n");
                return 2;
            }
        } else {
            fprintf(stderr, "Error: unknown option '%s'\n", a);
            print_help(argv[0]);
            return 2;
        }
    }

    asmie_kops_t k_ref;
    asmie_kops_t k_asm;
    asmie_kernels_init(&k_ref, ASMIE_ISA_PORTABLE);
    asmie_kernels_init(&k_asm, UINT64_C(0));

    printf("=== ASMIE Standalone Multi-ISA Assembly Kernel Suite (Zero LLM!) ===\n");
    printf("  Reference : %s\n", k_ref.backend_name ? k_ref.backend_name : "portable-c99");
    printf("  Native ASM: %s (ISA=0x%016llx) | iters=%u\n\n",
           k_asm.backend_name ? k_asm.backend_name : "portable-c99",
           (unsigned long long)k_asm.active_isa,
           (unsigned)iters);

    printf("%-26s | %-15s | %9s | %9s | %9s | %7s | %s\n",
           "Kernel", "Dimensions", "MaxErr", "Ref (us)", "ASM (us)", "Speedup", "Status");
    printf("---------------------------+-----------------+-----------+-----------+-----------+---------+-------\n");

    int all_pass = 1;

    /* 1. T-MAC 1.58-bit Register-LUT GEMV (`gemv_tq1_58_lut`) */
    {
        const size_t M  = 256U;
        const size_t K  = 512U;
        const size_t nb = K / ASMIE_QK_TQ1_58;
        const size_t strips = M / ASMIE_TILE_M_TQ1_58;

        aligned_buf_t b_blk   = alloc_aligned64(M * nb * sizeof(asmie_block_tq1_58_t));
        aligned_buf_t b_tiles = alloc_aligned64(strips * nb * sizeof(asmie_tile_tq1_58_t));
        aligned_buf_t b_x     = alloc_aligned64(K * sizeof(float));
        aligned_buf_t b_lut   = alloc_aligned64(nb * sizeof(asmie_lut_block_tq1_58_t));
        aligned_buf_t b_yref  = alloc_aligned64(M * sizeof(float));
        aligned_buf_t b_yasm  = alloc_aligned64(M * sizeof(float));

        asmie_block_tq1_58_t *blks  = (asmie_block_tq1_58_t *)b_blk.ptr;
        asmie_tile_tq1_58_t  *tiles = (asmie_tile_tq1_58_t *)b_tiles.ptr;
        float                *x     = (float *)b_x.ptr;
        float                *y_ref = (float *)b_yref.ptr;
        float                *y_asm = (float *)b_yasm.ptr;

        size_t i, j;
        for (i = 0U; i < K; i++) x[i] = rng_f32(-1.5f, 1.5f);
        for (i = 0U; i < M * nb; i++) {
            blks[i].d = asmie_f32_to_f16(rng_f32(0.05f, 0.5f));
            for (j = 0U; j < 32U; j++) {
                uint8_t lo = (uint8_t)rng_int(0, 8);
                uint8_t hi = (uint8_t)rng_int(0, 8);
                blks[i].qs[j] = (uint8_t)(lo | (hi << 4));
            }
        }
        for (i = 0U; i < strips; i++) {
            k_asm.pack_tile_tq1_58(tiles + i * nb, blks + i * ASMIE_TILE_M_TQ1_58 * nb, K);
        }
        k_asm.lut_build_tq1_58(b_lut.ptr, x, K);

        uint64_t t0 = asmie_time_ns();
        for (i = 0U; i < (size_t)iters; i++) {
            k_ref.gemv_tq1_58_lut(y_ref, tiles, b_lut.ptr, M, K);
        }
        uint64_t t1 = asmie_time_ns();
        for (i = 0U; i < (size_t)iters; i++) {
            k_asm.gemv_tq1_58_lut(y_asm, tiles, b_lut.ptr, M, K);
        }
        uint64_t t2 = asmie_time_ns();

        float err  = max_abs_err(y_ref, y_asm, M);
        int   pass = (err < 1e-4f);
        all_pass   = all_pass && pass;
        print_row("gemv_tq1_58_lut", "256x512", err,
                  (double)(t1 - t0) / (1000.0 * (double)iters),
                  (double)(t2 - t1) / (1000.0 * (double)iters), pass);

        free_aligned64(&b_yasm); free_aligned64(&b_yref); free_aligned64(&b_lut);
        free_aligned64(&b_x); free_aligned64(&b_tiles); free_aligned64(&b_blk);
    }

    /* 2. GGML Q4_K x Q8_K Super-Block GEMV (`gemv_q4_k_q8_k`) */
    {
        const size_t M  = 256U;
        const size_t K  = 512U;
        const size_t nb = K / ASMIE_QK_Q4_K;

        aligned_buf_t b_w    = alloc_aligned64(M * nb * sizeof(asmie_block_q4_k_t));
        aligned_buf_t b_x    = alloc_aligned64(K * sizeof(float));
        aligned_buf_t b_xq8k = alloc_aligned64(nb * sizeof(asmie_block_q8_k_t));
        aligned_buf_t b_yref = alloc_aligned64(M * sizeof(float));
        aligned_buf_t b_yasm = alloc_aligned64(M * sizeof(float));

        asmie_block_q4_k_t *wb    = (asmie_block_q4_k_t *)b_w.ptr;
        float              *x     = (float *)b_x.ptr;
        float              *y_ref = (float *)b_yref.ptr;
        float              *y_asm = (float *)b_yasm.ptr;

        size_t i, j;
        for (i = 0U; i < K; i++) x[i] = rng_f32(-1.0f, 1.0f);
        for (i = 0U; i < M * nb; i++) {
            wb[i].d    = asmie_f32_to_f16(rng_f32(0.01f, 0.2f));
            wb[i].dmin = asmie_f32_to_f16(rng_f32(0.005f, 0.1f));
            for (j = 0U; j < 12U; j++)  wb[i].scales[j] = (uint8_t)rng_int(0, 255);
            for (j = 0U; j < 128U; j++) wb[i].qs[j]     = (uint8_t)rng_int(0, 255);
        }
        k_asm.quantize_row_q8_k(b_xq8k.ptr, x, K);

        uint64_t t0 = asmie_time_ns();
        for (i = 0U; i < (size_t)iters; i++) {
            k_ref.gemv_q4_k_q8_k(y_ref, wb, b_xq8k.ptr, M, K);
        }
        uint64_t t1 = asmie_time_ns();
        for (i = 0U; i < (size_t)iters; i++) {
            k_asm.gemv_q4_k_q8_k(y_asm, wb, b_xq8k.ptr, M, K);
        }
        uint64_t t2 = asmie_time_ns();

        float err  = max_abs_err(y_ref, y_asm, M);
        int   pass = (err < 1e-3f);
        all_pass   = all_pass && pass;
        print_row("gemv_q4_k_q8_k", "256x512", err,
                  (double)(t1 - t0) / (1000.0 * (double)iters),
                  (double)(t2 - t1) / (1000.0 * (double)iters), pass);

        free_aligned64(&b_yasm); free_aligned64(&b_yref); free_aligned64(&b_xq8k);
        free_aligned64(&b_x); free_aligned64(&b_w);
    }

    /* 3. Register-Tiled Prefill GEMM (`gemm_tiled_f32`) */
    {
        const uint32_t M = 32U;
        const uint32_t N = 128U;
        const uint32_t K = 256U;

        aligned_buf_t b_a    = alloc_aligned64((size_t)M * (size_t)K * sizeof(float));
        aligned_buf_t b_b    = alloc_aligned64((size_t)N * (size_t)K * sizeof(float));
        aligned_buf_t b_cref = alloc_aligned64((size_t)M * (size_t)N * sizeof(float));
        aligned_buf_t b_casm = alloc_aligned64((size_t)M * (size_t)N * sizeof(float));

        float *a     = (float *)b_a.ptr;
        float *b     = (float *)b_b.ptr;
        float *c_ref = (float *)b_cref.ptr;
        float *c_asm = (float *)b_casm.ptr;

        size_t i;
        for (i = 0U; i < (size_t)M * (size_t)K; i++) a[i] = rng_f32(-0.5f, 0.5f);
        for (i = 0U; i < (size_t)N * (size_t)K; i++) b[i] = rng_f32(-0.5f, 0.5f);

        asmie_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.m         = M;
        gp.n         = N;
        gp.k         = K;
        gp.flags     = ASMIE_GEMM_FLAG_B_TRANSPOSE;
        gp.ldc_bytes = (uint64_t)N * sizeof(float);
        gp.lda_bytes = (uint64_t)K * sizeof(float);
        gp.ldb_bytes = (uint64_t)K * sizeof(float);
        gp.dtype_a   = ASMIE_DTYPE_F32;
        gp.dtype_b   = ASMIE_DTYPE_F32;

        uint64_t t0 = asmie_time_ns();
        for (i = 0U; i < (size_t)iters; i++) {
            k_ref.gemm_tiled_f32(c_ref, a, b, &gp);
        }
        uint64_t t1 = asmie_time_ns();
        for (i = 0U; i < (size_t)iters; i++) {
            k_asm.gemm_tiled_f32(c_asm, a, b, &gp);
        }
        uint64_t t2 = asmie_time_ns();

        float err  = max_abs_err(c_ref, c_asm, (size_t)M * (size_t)N);
        int   pass = (err < 1e-4f);
        all_pass   = all_pass && pass;
        print_row("gemm_tiled_f32", "32x128x256", err,
                  (double)(t1 - t0) / (1000.0 * (double)iters),
                  (double)(t2 - t1) / (1000.0 * (double)iters), pass);

        free_aligned64(&b_casm); free_aligned64(&b_cref); free_aligned64(&b_b); free_aligned64(&b_a);
    }

    /* 4. Fused RMSNorm + Q8_0 Quantization (`rmsnorm_quant_q8_0`) */
    {
        const size_t N  = 1024U;
        const size_t nb = N / ASMIE_QK_Q8_0;

        aligned_buf_t b_x    = alloc_aligned64(N * sizeof(float));
        aligned_buf_t b_w    = alloc_aligned64(N * sizeof(float));
        aligned_buf_t b_qref = alloc_aligned64(nb * sizeof(asmie_block_q8_0_t));
        aligned_buf_t b_qasm = alloc_aligned64(nb * sizeof(asmie_block_q8_0_t));
        aligned_buf_t b_dref = alloc_aligned64(N * sizeof(float));
        aligned_buf_t b_dasm = alloc_aligned64(N * sizeof(float));

        float *x = (float *)b_x.ptr;
        float *w = (float *)b_w.ptr;
        size_t i;
        for (i = 0U; i < N; i++) {
            x[i] = rng_f32(-2.0f, 2.0f);
            w[i] = rng_f32(0.5f, 1.5f);
        }

        uint64_t t0 = asmie_time_ns();
        for (i = 0U; i < (size_t)iters; i++) {
            k_ref.rmsnorm_quant_q8_0(b_qref.ptr, x, w, N, 1e-5f);
        }
        uint64_t t1 = asmie_time_ns();
        for (i = 0U; i < (size_t)iters; i++) {
            k_asm.rmsnorm_quant_q8_0(b_qasm.ptr, x, w, N, 1e-5f);
        }
        uint64_t t2 = asmie_time_ns();

        k_ref.dequantize_row_q8_0((float *)b_dref.ptr, b_qref.ptr, N);
        k_ref.dequantize_row_q8_0((float *)b_dasm.ptr, b_qasm.ptr, N);

        float err  = max_abs_err((float *)b_dref.ptr, (float *)b_dasm.ptr, N);
        int   pass = (err < 5e-2f);
        all_pass   = all_pass && pass;
        print_row("rmsnorm_quant_q8_0", "N=1024", err,
                  (double)(t1 - t0) / (1000.0 * (double)iters),
                  (double)(t2 - t1) / (1000.0 * (double)iters), pass);

        free_aligned64(&b_dasm); free_aligned64(&b_dref); free_aligned64(&b_qasm);
        free_aligned64(&b_qref); free_aligned64(&b_w); free_aligned64(&b_x);
    }

    /* 5. Fused Gate+Up SwiGLU Projection (`fused_gate_up_swiglu_f32`) */
    {
        const size_t M = 256U;
        const size_t K = 256U;

        aligned_buf_t b_wg   = alloc_aligned64(M * K * sizeof(float));
        aligned_buf_t b_wu   = alloc_aligned64(M * K * sizeof(float));
        aligned_buf_t b_x    = alloc_aligned64(K * sizeof(float));
        aligned_buf_t b_oref = alloc_aligned64(M * sizeof(float));
        aligned_buf_t b_oasm = alloc_aligned64(M * sizeof(float));

        float *wg    = (float *)b_wg.ptr;
        float *wu    = (float *)b_wu.ptr;
        float *x     = (float *)b_x.ptr;
        float *o_ref = (float *)b_oref.ptr;
        float *o_asm = (float *)b_oasm.ptr;

        size_t i;
        for (i = 0U; i < M * K; i++) {
            wg[i] = rng_f32(-0.25f, 0.25f);
            wu[i] = rng_f32(-0.25f, 0.25f);
        }
        for (i = 0U; i < K; i++) x[i] = rng_f32(-1.0f, 1.0f);

        uint64_t t0 = asmie_time_ns();
        for (i = 0U; i < (size_t)iters; i++) {
            k_ref.fused_gate_up_swiglu_f32(o_ref, wg, wu, x, M, K);
        }
        uint64_t t1 = asmie_time_ns();
        for (i = 0U; i < (size_t)iters; i++) {
            k_asm.fused_gate_up_swiglu_f32(o_asm, wg, wu, x, M, K);
        }
        uint64_t t2 = asmie_time_ns();

        float err  = max_abs_err(o_ref, o_asm, M);
        int   pass = (err < 1e-4f);
        all_pass   = all_pass && pass;
        print_row("fused_gate_up_swiglu_f32", "256x256", err,
                  (double)(t1 - t0) / (1000.0 * (double)iters),
                  (double)(t2 - t1) / (1000.0 * (double)iters), pass);

        free_aligned64(&b_oasm); free_aligned64(&b_oref); free_aligned64(&b_x);
        free_aligned64(&b_wu); free_aligned64(&b_wg);
    }

    /* 6. Online-Tiled FlashAttention Head (`flash_attn_head_f32`) */
    {
        const uint32_t kv_len   = 128U;
        const uint32_t head_dim = 64U;

        aligned_buf_t b_q    = alloc_aligned64((size_t)head_dim * sizeof(float));
        aligned_buf_t b_k    = alloc_aligned64((size_t)kv_len * (size_t)head_dim * sizeof(float));
        aligned_buf_t b_v    = alloc_aligned64((size_t)kv_len * (size_t)head_dim * sizeof(float));
        aligned_buf_t b_scr  = alloc_aligned64((size_t)head_dim * sizeof(float));
        aligned_buf_t b_oref = alloc_aligned64((size_t)head_dim * sizeof(float));
        aligned_buf_t b_oasm = alloc_aligned64((size_t)head_dim * sizeof(float));

        float *q     = (float *)b_q.ptr;
        float *kc    = (float *)b_k.ptr;
        float *vc    = (float *)b_v.ptr;
        float *o_ref = (float *)b_oref.ptr;
        float *o_asm = (float *)b_oasm.ptr;

        size_t i;
        for (i = 0U; i < (size_t)head_dim; i++) q[i] = rng_f32(-1.0f, 1.0f);
        for (i = 0U; i < (size_t)kv_len * (size_t)head_dim; i++) {
            kc[i] = rng_f32(-1.0f, 1.0f);
            vc[i] = rng_f32(-1.0f, 1.0f);
        }

        asmie_attn_params_t ap;
        memset(&ap, 0, sizeof(ap));
        ap.k_cache         = kc;
        ap.v_cache         = vc;
        ap.scratch         = (float *)b_scr.ptr;
        ap.kv_len          = kv_len;
        ap.head_dim        = head_dim;
        ap.v_head_dim      = head_dim;
        ap.kv_stride_bytes = head_dim * (uint32_t)sizeof(float);
        ap.kv_dtype        = ASMIE_DTYPE_F32;
        ap.scale           = 1.0f / sqrtf((float)head_dim);

        uint64_t t0 = asmie_time_ns();
        for (i = 0U; i < (size_t)iters; i++) {
            k_ref.flash_attn_head_f32(o_ref, q, &ap);
        }
        uint64_t t1 = asmie_time_ns();
        for (i = 0U; i < (size_t)iters; i++) {
            k_asm.flash_attn_head_f32(o_asm, q, &ap);
        }
        uint64_t t2 = asmie_time_ns();

        float err  = max_abs_err(o_ref, o_asm, (size_t)head_dim);
        int   pass = (err < 1e-5f);
        all_pass   = all_pass && pass;
        print_row("flash_attn_head_f32", "T=128, D=64", err,
                  (double)(t1 - t0) / (1000.0 * (double)iters),
                  (double)(t2 - t1) / (1000.0 * (double)iters), pass);

        free_aligned64(&b_oasm); free_aligned64(&b_oref); free_aligned64(&b_scr);
        free_aligned64(&b_v); free_aligned64(&b_k); free_aligned64(&b_q);
    }

    printf("\n[DONE] Standalone assembly kernel verification: %s\n",
           all_pass ? "ALL 6 KERNELS PASSED" : "FAILED");
    return all_pass ? 0 : 1;
}
