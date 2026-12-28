/*
 * ASMIE - Assembly Inference Engine
 * src/accel/asmie_sampler_v5.c - SOTA Samplers: DRY, Top-NSigma, DoLa APC,
 *                                DynaTemp, XTC & Mirostat v2
 *
 * Strictly freestanding ISO C99 (zero malloc, zero libc, zero math.h).
 * All transforms operate in-place over logits[0..vocab_size-1] with log-space
 * pre-filtering for sub-100us execution on 151,936-token vocabularies.
 *
 * Wave-2 owner: asmie-v05-tok-gram-samp
 */

#include "accel_internal.h"

#if !ASMIE_ARCH_ARM_CORTEX_M

static uint64_t samp_v5_xorshift64s(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0U) {
        x = UINT64_C(0x9E3779B97F4A7C15);
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(0x2545F4914F6CDD1D);
}

static float samp_v5_rand_f32(uint64_t *rng_state) {
    uint64_t local = UINT64_C(0x9E3779B97F4A7C15);
    uint64_t *st   = rng_state ? rng_state : &local;
    uint64_t  r    = samp_v5_xorshift64s(st);
    return (float)(r >> 40) * (1.0f / 16777216.0f);
}

static float samp_v5_pow_u32(float base, uint32_t exp) {
    float res = 1.0f;
    float cur = base;
    if (exp > 32U) {
        exp = 32U; /* Bound exponent to avoid FP32 Inf overflow */
    }
    while (exp > 0U) {
        if ((exp & 1U) != 0U) {
            res *= cur;
        }
        cur *= cur;
        exp >>= 1;
    }
    return res;
}

static int samp_v5_find_finite_max(const float *logits,
                                   uint32_t vocab_size,
                                   float *max_out,
                                   uint32_t *max_idx_out,
                                   uint32_t *n_finite_out) {
    float    best     = -3.402823466e+38f;
    uint32_t best_idx = 0U;
    uint32_t n_fin    = 0U;
    uint32_t i;

    for (i = 0U; i < vocab_size; i++) {
        float v = logits[i];
        if (!asmie_fs_isfinitef(v)) {
            continue;
        }
        if (n_fin == 0U || v > best) {
            best     = v;
            best_idx = i;
        }
        n_fin++;
    }
    if (n_fin == 0U) {
        return 0;
    }
    *max_out      = best;
    *max_idx_out  = best_idx;
    *n_finite_out = n_fin;
    return 1;
}

/* ============================================================================
 * 1. DRY (Don't Repeat Yourself) Exponential N-Gram Sequence Penalty
 * ============================================================================ */

static void samp_v5_apply_dry(float *logits,
                              uint32_t vocab_size,
                              const int32_t *recent_tokens,
                              uint32_t recent_count,
                              const asmie_sampler_ext_t *ext) {
    if (!recent_tokens || recent_count < 2U ||
        !asmie_fs_isfinitef(ext->dry_multiplier) || ext->dry_multiplier <= 0.0f) {
        return;
    }
    uint32_t win = recent_count;
    if (ext->dry_penalty_last_n > 0U && ext->dry_penalty_last_n < win) {
        win = ext->dry_penalty_last_n;
    }
    if (win < 2U) {
        return;
    }

    const int32_t *hist = recent_tokens + (recent_count - win);
    uint32_t allow_len  = (ext->dry_allowed_length > 0U) ? ext->dry_allowed_length : 2U;
    float    base       = (asmie_fs_isfinitef(ext->dry_base) && ext->dry_base > 0.0f)
                              ? ext->dry_base
                              : 1.75f;
    int32_t  last_tok   = hist[win - 1U];

    /* Deduplicate penalized continuation tokens on stack (zero malloc!) */
    int32_t  hit_tok[256];
    uint32_t hit_len[256];
    uint32_t n_hits = 0U;

    uint32_t pos = win - 1U;
    while (pos > 0U) {
        pos--;
        if (hist[pos] != last_tok) {
            continue;
        }
        /* Extend backward match as far as possible (capped at 64) */
        uint32_t mlen = 1U;
        while (mlen <= pos && mlen < 64U &&
               hist[pos - mlen] == hist[win - 1U - mlen]) {
            mlen++;
        }
        if (mlen < allow_len) {
            continue;
        }
        int32_t next_tok = hist[pos + 1U];
        if (next_tok < 0 || (uint32_t)next_tok >= vocab_size) {
            continue;
        }
        uint32_t k;
        int      found = 0;
        for (k = 0U; k < n_hits; k++) {
            if (hit_tok[k] == next_tok) {
                if (mlen > hit_len[k]) {
                    hit_len[k] = mlen;
                }
                found = 1;
                break;
            }
        }
        if (!found && n_hits < 256U) {
            hit_tok[n_hits] = next_tok;
            hit_len[n_hits] = mlen;
            n_hits++;
        }
    }

    uint32_t k;
    for (k = 0U; k < n_hits; k++) {
        int32_t tid = hit_tok[k];
        float   v   = logits[tid];
        if (!asmie_fs_isfinitef(v)) {
            continue;
        }
        uint32_t excess  = hit_len[k] - allow_len;
        float    penalty = ext->dry_multiplier * samp_v5_pow_u32(base, excess);
        if (asmie_fs_isfinitef(penalty)) {
            logits[tid] = v - penalty;
        }
    }
}

/* ============================================================================
 * 2. Top-NSigma (Liu et al. arXiv:2411.07641): Keep z >= max(z) - n * sigma
 * ============================================================================ */

static void samp_v5_apply_top_nsigma(float *logits,
                                     uint32_t vocab_size,
                                     float n_sigma) {
    if (!asmie_fs_isfinitef(n_sigma) || n_sigma <= 0.0f) {
        return;
    }
    const float neg_inf = asmie_bits_to_f32(UINT32_C(0xFF800000));
    float    max_z   = 0.0f;
    uint32_t max_idx = 0U;
    uint32_t n_fin   = 0U;
    double   sum     = 0.0;
    uint32_t i;

    for (i = 0U; i < vocab_size; i++) {
        float v = logits[i];
        if (!asmie_fs_isfinitef(v)) {
            continue;
        }
        if (n_fin == 0U || v > max_z) {
            max_z   = v;
            max_idx = i;
        }
        sum += (double)v;
        n_fin++;
    }
    if (n_fin <= 1U) {
        return;
    }

    double mean   = sum / (double)n_fin;
    double var_sq = 0.0;
    for (i = 0U; i < vocab_size; i++) {
        float v = logits[i];
        if (!asmie_fs_isfinitef(v)) {
            continue;
        }
        double d = (double)v - mean;
        var_sq += d * d;
    }
    float sigma = asmie_fs_sqrtf((float)(var_sq / (double)n_fin));
    if (!(sigma > 0.0f) || !asmie_fs_isfinitef(sigma)) {
        return;
    }

    float thresh = max_z - n_sigma * sigma;
    for (i = 0U; i < vocab_size; i++) {
        if (i == max_idx) {
            continue;
        }
        float v = logits[i];
        if (asmie_fs_isfinitef(v) && v < thresh) {
            logits[i] = neg_inf;
        }
    }
}

/* ============================================================================
 * 3. DoLa Adaptive Plausibility Constraint (Chuang et al. ICLR 2024)
 * ============================================================================ */

static void samp_v5_apply_dola_apc(float *logits,
                                   uint32_t vocab_size,
                                   float alpha) {
    if (!asmie_fs_isfinitef(alpha) || alpha <= 0.0f) {
        return;
    }
    if (alpha > 1.0f) {
        alpha = 1.0f;
    }
    float    max_z   = 0.0f;
    uint32_t max_idx = 0U;
    uint32_t n_fin   = 0U;
    if (!samp_v5_find_finite_max(logits, vocab_size, &max_z, &max_idx, &n_fin) || n_fin <= 1U) {
        return;
    }
    /* V^(c) = {w : p(w) >= alpha * max(p)} <=> z_w >= max_z + ln(alpha) */
    const float neg_inf = asmie_bits_to_f32(UINT32_C(0xFF800000));
    float thresh = max_z + asmie_fs_logf(alpha);
    uint32_t i;
    for (i = 0U; i < vocab_size; i++) {
        if (i == max_idx) {
            continue;
        }
        float v = logits[i];
        if (asmie_fs_isfinitef(v) && v < thresh) {
            logits[i] = neg_inf;
        }
    }
}

/* ============================================================================
 * 4. DynaTemp (Entropy-Adaptive Temperature, arXiv:2309.02772)
 * ============================================================================ */

static void samp_v5_apply_dynatemp(float *logits,
                                   uint32_t vocab_size,
                                   float range,
                                   float exponent) {
    if (!asmie_fs_isfinitef(range) || range <= 0.0f) {
        return;
    }
    float    max_z   = 0.0f;
    uint32_t max_idx = 0U;
    uint32_t n_fin   = 0U;
    if (!samp_v5_find_finite_max(logits, vocab_size, &max_z, &max_idx, &n_fin) || n_fin <= 1U) {
        return;
    }

    /* Compute unnormalized Z and sum(w * (z - max_z)) in log-space-filtered single pass */
    float  cut   = max_z - 20.0f;
    double sum_w = 0.0;
    double sum_wd = 0.0;
    uint32_t i;
    for (i = 0U; i < vocab_size; i++) {
        float v = logits[i];
        if (!asmie_fs_isfinitef(v) || v < cut) {
            continue;
        }
        float d = v - max_z;
        float w = asmie_fs_expf(d);
        sum_w  += (double)w;
        sum_wd += (double)w * (double)d;
    }
    if (!(sum_w > 0.0)) {
        return;
    }

    /* Exact Shannon entropy H = ln(Z) - (1/Z) * sum(w_i * (z_i - max_z)) */
    float H     = asmie_fs_logf((float)sum_w) - (float)(sum_wd / sum_w);
    float H_max = asmie_fs_logf((float)n_fin);
    if (!(H_max > 0.0f)) {
        return;
    }
    float norm_h = H / H_max;
    if (norm_h < 0.0f) norm_h = 0.0f;
    if (norm_h > 1.0f) norm_h = 1.0f;

    float exp_p = (asmie_fs_isfinitef(exponent) && exponent > 0.0f) ? exponent : 1.0f;
    float curve;
    if (norm_h <= 0.0f) {
        curve = 0.0f;
    } else if (norm_h >= 1.0f) {
        curve = 1.0f;
    } else if (exp_p == 1.0f) {
        curve = norm_h;
    } else {
        curve = asmie_fs_expf(exp_p * asmie_fs_logf(norm_h));
    }

    float t_min = 1.0f - range;
    if (t_min < 0.05f) t_min = 0.05f;
    float t_max = 1.0f + range;
    float t_dyn = t_min + (t_max - t_min) * curve;
    if (!(t_dyn > 0.0f) || !asmie_fs_isfinitef(t_dyn)) {
        return;
    }

    float inv_t = 1.0f / t_dyn;
    for (i = 0U; i < vocab_size; i++) {
        float v = logits[i];
        if (asmie_fs_isfinitef(v)) {
            logits[i] = max_z + (v - max_z) * inv_t;
        }
    }
}

/* ============================================================================
 * 5. XTC (Exclude Top Choices, Weidmann et al.)
 * ============================================================================ */

static void samp_v5_apply_xtc(float *logits,
                              uint32_t vocab_size,
                              float probability,
                              float threshold,
                              uint64_t *rng_state) {
    if (!asmie_fs_isfinitef(probability) || probability <= 0.0f ||
        !asmie_fs_isfinitef(threshold) || threshold <= 0.0f || threshold > 0.5f) {
        return;
    }
    if (samp_v5_rand_f32(rng_state) >= probability) {
        return;
    }

    float    max_z   = 0.0f;
    uint32_t max_idx = 0U;
    uint32_t n_fin   = 0U;
    if (!samp_v5_find_finite_max(logits, vocab_size, &max_z, &max_idx, &n_fin) || n_fin < 2U) {
        return;
    }

    /* Log-space pre-filter: p_i >= threshold implies exp(z_i - max_z) >= threshold */
    float  cut_z   = max_z - 20.0f;
    float  cut_top = max_z + asmie_fs_logf(threshold) - 1e-4f;
    double sum_w   = 0.0;

    uint32_t top_ids[128];
    float    top_w[128];
    uint32_t n_top = 0U;
    uint32_t i;

    for (i = 0U; i < vocab_size; i++) {
        float v = logits[i];
        if (!asmie_fs_isfinitef(v) || v < cut_z) {
            continue;
        }
        float w = asmie_fs_expf(v - max_z);
        sum_w += (double)w;
        if (v >= cut_top && n_top < 128U) {
            top_ids[n_top] = i;
            top_w[n_top]   = w;
            n_top++;
        }
    }
    if (!(sum_w > 0.0) || n_top < 2U) {
        return;
    }

    float    inv_z = (float)(1.0 / sum_w);
    uint32_t qual_ids[128];
    float    qual_p[128];
    uint32_t n_qual = 0U;
    for (i = 0U; i < n_top; i++) {
        float p = top_w[i] * inv_z;
        if (p >= threshold) {
            qual_ids[n_qual] = top_ids[i];
            qual_p[n_qual]   = p;
            n_qual++;
        }
    }
    if (n_qual < 2U) {
        return;
    }

    /* Keep ONLY the least probable choice among S = {i : p_i >= threshold}; mask the rest */
    uint32_t keep_pos = 0U;
    for (i = 1U; i < n_qual; i++) {
        if (qual_p[i] < qual_p[keep_pos] ||
            (qual_p[i] == qual_p[keep_pos] && qual_ids[i] > qual_ids[keep_pos])) {
            keep_pos = i;
        }
    }

    const float neg_inf = asmie_bits_to_f32(UINT32_C(0xFF800000));
    for (i = 0U; i < n_qual; i++) {
        if (i != keep_pos) {
            logits[qual_ids[i]] = neg_inf;
        }
    }
}

/* ============================================================================
 * 6. Mirostat v2 (Basu et al. ICLR 2021): Surprise Cutoff + Closed-Loop mu
 * ============================================================================ */

static void samp_v5_apply_mirostat_v2(float *logits,
                                      uint32_t vocab_size,
                                      asmie_sampler_ext_t *ext,
                                      uint64_t *rng_state) {
    float tau = (asmie_fs_isfinitef(ext->mirostat_tau) && ext->mirostat_tau > 0.0f)
                    ? ext->mirostat_tau
                    : 5.0f;
    float eta = (asmie_fs_isfinitef(ext->mirostat_eta) && ext->mirostat_eta > 0.0f)
                    ? ext->mirostat_eta
                    : 0.1f;
    float mu  = (asmie_fs_isfinitef(ext->mirostat_mu) && ext->mirostat_mu > 0.0f)
                    ? ext->mirostat_mu
                    : (2.0f * tau);

    float    max_z   = 0.0f;
    uint32_t max_idx = 0U;
    uint32_t n_fin   = 0U;
    if (!samp_v5_find_finite_max(logits, vocab_size, &max_z, &max_idx, &n_fin) || n_fin == 0U) {
        return;
    }

    /* Compute softmax partition Z in log-space-filtered pass */
    float  cut_z = max_z - 22.0f;
    double sum_w = 0.0;
    uint32_t i;
    for (i = 0U; i < vocab_size; i++) {
        float v = logits[i];
        if (!asmie_fs_isfinitef(v) || v < cut_z) {
            continue;
        }
        sum_w += (double)asmie_fs_expf(v - max_z);
    }
    if (!(sum_w > 0.0)) {
        return;
    }

    /*
     * Surprise s_i = -log2(p_i) = (ln(Z) - (z_i - max_z)) / ln(2) <= mu
     *   <=> z_i >= max_z + ln(Z) - mu * ln(2)
     */
    const float ln2     = 0.69314718056f;
    const float inv_ln2 = 1.44269504089f;
    const float neg_inf = asmie_bits_to_f32(UINT32_C(0xFF800000));
    float ln_z          = asmie_fs_logf((float)sum_w);
    float thresh_z      = max_z + ln_z - mu * ln2;

    double kept_w       = 0.0;
    double kept_ws      = 0.0;
    uint32_t n_kept     = 0U;

    for (i = 0U; i < vocab_size; i++) {
        float v = logits[i];
        if (!asmie_fs_isfinitef(v)) {
            continue;
        }
        if (i != max_idx && v < thresh_z) {
            logits[i] = neg_inf;
            continue;
        }
        float w = (v >= cut_z) ? asmie_fs_expf(v - max_z) : 0.0f;
        float s = (ln_z - (v - max_z)) * inv_ln2;
        kept_w  += (double)w;
        kept_ws += (double)w * (double)s;
        n_kept++;
    }

    /* Closed-loop mu update: sample observed surprise (or expected surprise) */
    float obs_s = tau;
    if (kept_w > 0.0) {
        if (rng_state != NULL && n_kept > 0U) {
            float  u   = samp_v5_rand_f32(rng_state) * (float)kept_w;
            double cdf = 0.0;
            obs_s      = (float)(kept_ws / kept_w);
            for (i = 0U; i < vocab_size; i++) {
                float v = logits[i];
                if (!asmie_fs_isfinitef(v) || v < cut_z) {
                    continue;
                }
                float w = asmie_fs_expf(v - max_z);
                cdf += (double)w;
                if ((double)u < cdf) {
                    obs_s = (ln_z - (v - max_z)) * inv_ln2;
                    break;
                }
            }
        } else {
            obs_s = (float)(kept_ws / kept_w);
        }
    }

    mu -= eta * (obs_s - tau);
    if (mu < 0.1f)  mu = 0.1f;
    if (mu > 64.0f) mu = 64.0f;
    ext->mirostat_mu = mu;
}

/* ============================================================================
 * 7. Public v0.5 SOTA Sampler APIs
 * ============================================================================ */

asmie_sampler_ext_t asmie_sampler_ext_default(void) {
    asmie_sampler_ext_t ext;
    asmie_fs_memzero(&ext, sizeof(ext));
    ext.struct_size        = (uint32_t)sizeof(asmie_sampler_ext_t);
    ext.flags              = 0U;
    ext.top_nsigma         = 0.0f;
    ext.dry_multiplier     = 0.0f;
    ext.dry_base           = 1.75f;
    ext.dry_allowed_length = 2U;
    ext.dry_penalty_last_n = 0U;
    ext.xtc_probability    = 0.0f;
    ext.xtc_threshold      = 0.1f;
    ext.dynatemp_range     = 0.0f;
    ext.dynatemp_exponent  = 1.0f;
    ext.mirostat_tau       = 5.0f;
    ext.mirostat_eta       = 0.1f;
    ext.mirostat_mu        = 10.0f;
    ext.dola_early_layer   = 0U;
    ext.dola_alpha         = 0.1f;
    ext.dola_beta          = 0.5f;
    return ext;
}

asmie_status_t asmie_sampler_apply_ext(float *logits,
                                       uint32_t vocab_size,
                                       const int32_t *recent_tokens,
                                       uint32_t recent_count,
                                       asmie_sampler_ext_t *ext,
                                       uint64_t *rng_state) {
    if (!logits || vocab_size == 0U || !ext) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (ext->struct_size != (uint32_t)sizeof(asmie_sampler_ext_t)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (ext->flags == 0U) {
        return ASMIE_OK;
    }

    /* Canonical pipeline: DRY -> Top-NSigma -> DoLa APC -> DynaTemp -> XTC -> Mirostat v2 */
    if ((ext->flags & ASMIE_SAMPLER_EXT_FLAG_DRY) != 0U) {
        samp_v5_apply_dry(logits, vocab_size, recent_tokens, recent_count, ext);
    }
    if ((ext->flags & ASMIE_SAMPLER_EXT_FLAG_TOP_NSIGMA) != 0U) {
        samp_v5_apply_top_nsigma(logits, vocab_size, ext->top_nsigma);
    }
    if ((ext->flags & ASMIE_SAMPLER_EXT_FLAG_DOLA) != 0U) {
        samp_v5_apply_dola_apc(logits, vocab_size, ext->dola_alpha);
    }
    if ((ext->flags & ASMIE_SAMPLER_EXT_FLAG_DYNATEMP) != 0U) {
        samp_v5_apply_dynatemp(logits, vocab_size, ext->dynatemp_range, ext->dynatemp_exponent);
    }
    if ((ext->flags & ASMIE_SAMPLER_EXT_FLAG_XTC) != 0U) {
        samp_v5_apply_xtc(logits, vocab_size, ext->xtc_probability, ext->xtc_threshold, rng_state);
    }
    if ((ext->flags & ASMIE_SAMPLER_EXT_FLAG_MIROSTAT_V2) != 0U) {
        samp_v5_apply_mirostat_v2(logits, vocab_size, ext, rng_state);
    }

    return ASMIE_OK;
}

asmie_status_t asmie_ctx_set_sampler_ext(asmie_ctx_t *ctx,
                                         const asmie_sampler_ext_t *ext) {
    asmie_v5_ctx_ext_t *v5;
    if (!ctx) {
        return ASMIE_ERR_INVALID_ARG;
    }
    v5 = asmie_ctx_get_v5_ext(ctx);
    if (!v5) {
        return ASMIE_ERR_UNSUPPORTED;
    }
    if (!ext) {
        v5->has_sampler_ext = 0U;
        return ASMIE_OK;
    }
    if (ext->struct_size != (uint32_t)sizeof(asmie_sampler_ext_t)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    v5->sampler_ext     = *ext;
    v5->has_sampler_ext = 1U;
    return ASMIE_OK;
}

#else /* ASMIE_ARCH_ARM_CORTEX_M */

asmie_sampler_ext_t asmie_sampler_ext_default(void) {
    asmie_sampler_ext_t ext;
    asmie_fs_memzero(&ext, sizeof(ext));
    ext.struct_size = (uint32_t)sizeof(asmie_sampler_ext_t);
    return ext;
}

asmie_status_t asmie_sampler_apply_ext(float *logits, uint32_t vocab_size,
                                       const int32_t *recent_tokens, uint32_t recent_count,
                                       asmie_sampler_ext_t *ext, uint64_t *rng_state) {
    ASMIE_UNUSED(logits); ASMIE_UNUSED(vocab_size); ASMIE_UNUSED(recent_tokens);
    ASMIE_UNUSED(recent_count); ASMIE_UNUSED(ext); ASMIE_UNUSED(rng_state);
    return ASMIE_ERR_UNSUPPORTED;
}

asmie_status_t asmie_ctx_set_sampler_ext(asmie_ctx_t *ctx, const asmie_sampler_ext_t *ext) {
    ASMIE_UNUSED(ctx); ASMIE_UNUSED(ext);
    return ASMIE_ERR_UNSUPPORTED;
}

#endif /* !ASMIE_ARCH_ARM_CORTEX_M */
