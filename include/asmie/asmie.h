/*
 * ASMIE - Assembly Inference Engine
 * asmie.h - Single-Header User-Facing C API Umbrella
 *
 * Pure, cross-platform assembly LLM inference engine supporting:
 *   x86_64 (SSE2/AVX2/AVX-512), AArch64 (NEON/DotProd/I8MM/SVE2),
 *   ARM Cortex-M bare-metal MCUs (M0+/M4/M7/M55), RISC-V (RV64GC+RVV 1.0),
 *   WebAssembly (SIMD128), and universal freestanding C99 fallback.
 */

#ifndef ASMIE_H
#define ASMIE_H

#include "asmie_platform.h"
#include "asmie_types.h"
#include "asmie_arena.h"
#include "asmie_kernels.h"
#include "asmie_model.h"
#include "asmie_formats.h"
#include "asmie_nano.h"

ASMIE_EXTERN_C_BEGIN

/* ============================================================================
 * High-Level Streaming Generation API
 * ============================================================================ */

/*
 * Token emission callback invoked for each generated token.
 * Return 0 to continue generation, or non-zero to stop early.
 */
typedef int (*asmie_token_cb)(int32_t token_id, const char *piece,
                              size_t piece_len, void *user_ctx);

typedef struct asmie_gen_params_s {
    uint32_t               max_new_tokens;
    int32_t                stop_token_id; /* < 0 -> use model tokenizer eos_id */
    asmie_sampler_config_t sampler;
    asmie_token_cb         on_token;      /* Optional streaming callback */
    void                  *user_ctx;
} asmie_gen_params_t;

ASMIE_API asmie_gen_params_t asmie_gen_default_params(void);

/*
 * Generate up to `params->max_new_tokens` tokens given prompt token IDs.
 * Automatically utilizes multi-token prefill GEMM, fused decode microkernels,
 * and speculative decoding if configured on `ctx`.
 */
ASMIE_API asmie_status_t asmie_generate_tokens(asmie_ctx_t *ctx,
                                               const int32_t *prompt_tokens,
                                               uint32_t n_prompt,
                                               const asmie_gen_params_t *params,
                                               int32_t *out_tokens,
                                               uint32_t *n_generated_out);

/* Convenience text-to-text generation (uses embedded or loaded tokenizer). */
ASMIE_API asmie_status_t asmie_generate_text(asmie_ctx_t *ctx,
                                             const char *prompt,
                                             size_t prompt_len,
                                             const asmie_gen_params_t *params);

ASMIE_EXTERN_C_END

#endif /* ASMIE_H */
