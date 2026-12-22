/* ============================================================================
 * ASMIE (Assembly Inference Engine) — RISC-V RVV 1.0 VLA Assembly Microkernels
 * File: src/kernels/riscv/riscv_rvv.S
 *
 * Vector-Length-Agnostic (VLA) RVV 1.0 kernels (works across VLEN=128..1024+):
 *   - asmie_vec_dot_f32_rvv
 *   - asmie_gemv_f32_rvv        (4-row unrolled VLA, loads x once per 4 rows)
 *   - asmie_vec_dot_q8_0_q8_0_rvv
 *   - asmie_vec_dot_q4_0_q8_0_rvv
 *   - asmie_gemv_tq1_58_lut_rvv (16-row T-MAC register-LUT via vrgather.vv)
 *   - asmie_rmsnorm_f32_rvv
 *   - asmie_vec_add_f32_rvv
 *   - asmie_spin_barrier_wait_rv (amoadd.w.aqrl + Zihintpause)
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if ASMIE_ARCH_RISCV

ASMIE_FILE_HEADER

/* ----------------------------------------------------------------------------
 * 1. Atomic Cacheline-Isolated Spin Barrier (RV64A / RV32A)
 *    void asmie_spin_barrier_wait_rv(asmie_barrier_t *b, uint32_t n_threads)
 *      a0 = b, a1 = n_threads
 * ---------------------------------------------------------------------------- */
#if defined(__riscv_atomic)
ASMIE_FUNC_HIDDEN asmie_spin_barrier_wait_rv
    beqz    a0, .L_rv_bar_done
    li      t0, 1
    bleu    a1, t0, .L_rv_bar_done

    /* Acquire old generation before incrementing arrival counter */
    lw      t1, ASMIE_OFF_BARRIER_GEN(a0)
    fence   r, rw

    /* Atomic fetch-add count += 1 (full acquire-release ordering) */
    li      t2, 1
    amoadd.w.aqrl t3, t2, (a0)
    addi    t3, t3, 1
    beq     t3, a1, .L_rv_bar_last

ASMIE_ALIGN_LOOP
.L_rv_bar_spin:
    ASMIE_RV_PAUSE
    lw      t4, ASMIE_OFF_BARRIER_GEN(a0)
    beq     t4, t1, .L_rv_bar_spin
    fence   r, rw
    ret

.L_rv_bar_last:
    /* Reset count = 0 before releasing generation */
    sw      zero, ASMIE_OFF_BARRIER_COUNT(a0)
    fence   rw, w
    addi    t1, t1, 1
    sw      t1, ASMIE_OFF_BARRIER_GEN(a0)
    fence   rw, rw

.L_rv_bar_done:
    ret
ASMIE_FUNC_END asmie_spin_barrier_wait_rv
#endif /* __riscv_atomic */

/* ============================================================================
 * RVV 1.0 Vector-Length-Agnostic Compute Microkernels
 * ============================================================================ */
#if ASMIE_HAVE_RVV

/* ----------------------------------------------------------------------------
 * Local Helper: IEEE-754 binary16 (uint16 in t0) -> float32 (in ft0)
 * Clobbers: t0, t1, t2, t3, t4, ft0. Zero Zfh dependency!
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_LOCAL asmie_rv_f16_to_f32
    srli    t1, t0, 15                  /* sign bit */
    slli    t1, t1, 31
    srli    t2, t0, 10
    andi    t2, t2, 0x1F                /* exp (5 bits) */
    andi    t3, t0, 0x3FF               /* mant (10 bits) */
    beqz    t2, .L_rv_f16_zero_sub
    li      t4, 31
    beq     t2, t4, .L_rv_f16_inf_nan
    addi    t2, t2, 112
    slli    t2, t2, 23
    slli    t3, t3, 13
    or      t0, t1, t2
    or      t0, t0, t3
    fmv.w.x ft0, t0
    ret

.L_rv_f16_zero_sub:
    beqz    t3, .L_rv_f16_signed_zero
    li      t2, 113
.L_rv_f16_norm:
    slli    t3, t3, 1
    addi    t2, t2, -1
    andi    t4, t3, 0x400
    beqz    t4, .L_rv_f16_norm
    andi    t3, t3, 0x3FF
    slli    t2, t2, 23
    slli    t3, t3, 13
    or      t0, t1, t2
    or      t0, t0, t3
    fmv.w.x ft0, t0
    ret

.L_rv_f16_signed_zero:
    fmv.w.x ft0, t1
    ret

.L_rv_f16_inf_nan:
    li      t4, 0x7F800000
    slli    t3, t3, 13
    or      t0, t1, t4
    or      t0, t0, t3
    fmv.w.x ft0, t0
    ret
ASMIE_FUNC_END asmie_rv_f16_to_f32

/* ----------------------------------------------------------------------------
 * 2. vec_dot_f32 (VLA, LMUL=4, tail-undisturbed accumulation)
 *    void asmie_vec_dot_f32_rvv(float *out, const float *w, const float *x, size_t n)
 *      a0 = out, a1 = w, a2 = x, a3 = n
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_f32_rvv
    beqz    a0, .L_vdf32_ret
    beqz    a3, .L_vdf32_zero
    beqz    a1, .L_vdf32_zero
    beqz    a2, .L_vdf32_zero

    mv      t4, a3                      /* save original n for reduction vl */
    vsetvli t0, zero, e32, m4, ta, ma   /* VLMAX for e32,m4 */
    vmv.v.i v0, 0                       /* v0..v3 = 0.0f */

ASMIE_ALIGN_LOOP
.L_vdf32_loop:
    vsetvli t0, a3, e32, m4, tu, ma     /* tu preserves upper acc lanes on tail! */
    vle32.v v4, (a1)
    vle32.v v8, (a2)
    vfmacc.vv v0, v4, v8
    slli    t1, t0, 2
    add     a1, a1, t1
    add     a2, a2, t1
    sub     a3, a3, t0
    bnez    a3, .L_vdf32_loop

    /* Horizontal unordered float reduction over min(orig_n, VLMAX) lanes */
    vsetvli t0, t4, e32, m4, ta, ma
    vmv.s.x v12, zero                   /* scalar 0.0f in v12[0] */
    vfredusum.vs v12, v0, v12
    vfmv.f.s ft0, v12
    fsw     ft0, 0(a0)
    ret

.L_vdf32_zero:
    sw      zero, 0(a0)
.L_vdf32_ret:
    ret
ASMIE_FUNC_END asmie_vec_dot_f32_rvv

/* ----------------------------------------------------------------------------
 * 3. gemv_f32 (4-row unrolled VLA, LMUL=4, loads x once across 4 rows)
 *    void asmie_gemv_f32_rvv(float *y, const float *w, const float *x, size_t m, size_t k)
 *      a0 = y, a1 = w, a2 = x, a3 = m, a4 = k
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_f32_rvv
    ASMIE_RV_PROLOGUE 6, 0, 0
    beqz    a0, .L_gf32_done
    beqz    a3, .L_gf32_done
    beqz    a1, .L_gf32_null_in
    bnez    a2, .L_gf32_start
.L_gf32_null_in:
    li      a4, 0
.L_gf32_start:

    slli    s0, a4, 2                   /* s0 = row_bytes = k * 4 */
    li      t6, 4

.L_gf32_row4:
    bltu    a3, t6, .L_gf32_row1_check
    mv      s1, a1                      /* row 0 */
    add     s2, s1, s0                  /* row 1 */
    add     s3, s2, s0                  /* row 2 */
    add     s4, s3, s0                  /* row 3 */
    add     a1, s4, s0                  /* advance w by 4 rows */

    beqz    a4, .L_gf32_row4_zero

    mv      s5, a2                      /* cur x ptr */
    mv      t2, a4                      /* remaining k */
    vsetvli t0, zero, e32, m4, ta, ma
    vmv.v.i v0,  0                      /* acc row 0 */
    vmv.v.i v4,  0                      /* acc row 1 */
    vmv.v.i v8,  0                      /* acc row 2 */
    vmv.v.i v12, 0                      /* acc row 3 */

ASMIE_ALIGN_LOOP
.L_gf32_k4_loop:
    vsetvli t0, t2, e32, m4, tu, ma
    vle32.v v16, (s5)                   /* load x ONCE for all 4 rows */
    vle32.v v20, (s1)
    vfmacc.vv v0,  v16, v20
    vle32.v v24, (s2)
    vfmacc.vv v4,  v16, v24
    vle32.v v20, (s3)
    vfmacc.vv v8,  v16, v20
    vle32.v v24, (s4)
    vfmacc.vv v12, v16, v24

    slli    t1, t0, 2
    add     s5, s5, t1
    add     s1, s1, t1
    add     s2, s2, t1
    add     s3, s3, t1
    add     s4, s4, t1
    sub     t2, t2, t0
    bnez    t2, .L_gf32_k4_loop

    vsetvli t0, a4, e32, m4, ta, ma
    vmv.s.x v28, zero
    vfredusum.vs v16, v0,  v28
    vfredusum.vs v20, v4,  v28
    vfredusum.vs v24, v8,  v28
    vfredusum.vs v28, v12, v28
    vfmv.f.s ft0, v16
    vfmv.f.s ft1, v20
    vfmv.f.s ft2, v24
    vfmv.f.s ft3, v28
    fsw     ft0,  0(a0)
    fsw     ft1,  4(a0)
    fsw     ft2,  8(a0)
    fsw     ft3, 12(a0)
    j       .L_gf32_row4_next

.L_gf32_row4_zero:
    sw      zero,  0(a0)
    sw      zero,  4(a0)
    sw      zero,  8(a0)
    sw      zero, 12(a0)

.L_gf32_row4_next:
    addi    a0, a0, 16
    addi    a3, a3, -4
    bgeu    a3, t6, .L_gf32_row4

.L_gf32_row1_check:
    beqz    a3, .L_gf32_done

.L_gf32_row1:
    mv      s1, a1
    add     a1, a1, s0
    beqz    a4, .L_gf32_row1_zero

    mv      s5, a2
    mv      t2, a4
    vsetvli t0, zero, e32, m4, ta, ma
    vmv.v.i v0, 0

ASMIE_ALIGN_LOOP
.L_gf32_k1_loop:
    vsetvli t0, t2, e32, m4, tu, ma
    vle32.v v4, (s5)
    vle32.v v8, (s1)
    vfmacc.vv v0, v4, v8
    slli    t1, t0, 2
    add     s5, s5, t1
    add     s1, s1, t1
    sub     t2, t2, t0
    bnez    t2, .L_gf32_k1_loop

    vsetvli t0, a4, e32, m4, ta, ma
    vmv.s.x v12, zero
    vfredusum.vs v12, v0, v12
    vfmv.f.s ft0, v12
    fsw     ft0, 0(a0)
    j       .L_gf32_row1_next

.L_gf32_row1_zero:
    sw      zero, 0(a0)

.L_gf32_row1_next:
    addi    a0, a0, 4
    addi    a3, a3, -1
    bnez    a3, .L_gf32_row1

.L_gf32_done:
    ASMIE_RV_EPILOGUE 6, 0, 0
ASMIE_FUNC_END asmie_gemv_f32_rvv

/* ----------------------------------------------------------------------------
 * 4. vec_dot_q8_0_q8_0 (VLA widening int8*int8 -> int16 -> int32 reduction)
 *    void asmie_vec_dot_q8_0_q8_0_rvv(float *out, const void *w, const void *x_q8, size_t n)
 *      a0 = out, a1 = w, a2 = x_q8, a3 = n
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q8_0_q8_0_rvv
    ASMIE_RV_PROLOGUE 4, 1, 0
    beqz    a0, .L_vdq8_ret
    srli    s0, a3, 5                   /* nb = n / 32 */
    fmv.w.x ft5, zero                   /* float accumulator = 0.0f */
    beqz    s0, .L_vdq8_store
    beqz    a1, .L_vdq8_store
    beqz    a2, .L_vdq8_store

    mv      s1, a1                      /* w block ptr */
    mv      s2, a2                      /* x block ptr */

ASMIE_ALIGN_LOOP
.L_vdq8_blk:
    /* Decode FP16 scales d_w and d_x */
    lhu     t0, ASMIE_OFF_Q8_0_D(s1)
    call    asmie_rv_f16_to_f32
    fmv.s   ft1, ft0                    /* ft1 = d_w */
    lhu     t0, ASMIE_OFF_Q8_0_D(s2)
    call    asmie_rv_f16_to_f32
    fmul.s  ft1, ft1, ft0               /* ft1 = d_w * d_x */

    /* Strip-mine 32 signed bytes (VLA across VLEN=128..1024+) */
    addi    t5, s1, ASMIE_OFF_Q8_0_QS
    addi    t6, s2, ASMIE_OFF_Q8_0_QS
    li      s3, 32
    vsetvli t0, s3, e32, m1, ta, ma
    vmv.s.x v0, zero                    /* int32 block sum = 0 */

.L_vdq8_inner:
    vsetvli t0, s3, e8, m2, ta, ma
    vle8.v  v4, (t5)
    vle8.v  v6, (t6)
    vwmul.vv v8, v4, v6                 /* e16, m4 exact s8*s8 */
    vsetvli zero, t0, e16, m4, ta, ma
    vwredsum.vs v0, v8, v0              /* accumulate into e32 scalar v0[0] */
    add     t5, t5, t0
    add     t6, t6, t0
    sub     s3, s3, t0
    bnez    s3, .L_vdq8_inner

    /* Restore SEW=32 before vmv.x.s so all 32 bits of v0[0] are extracted! */
    li      t0, 1
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.x.s t2, v0
    fcvt.s.w ft2, t2
    fmadd.s ft5, ft2, ft1, ft5

    addi    s1, s1, ASMIE_SIZEOF_BLOCK_Q8_0
    addi    s2, s2, ASMIE_SIZEOF_BLOCK_Q8_0
    addi    s0, s0, -1
    bnez    s0, .L_vdq8_blk

.L_vdq8_store:
    fsw     ft5, 0(a0)
.L_vdq8_ret:
    ASMIE_RV_EPILOGUE 4, 1, 0
ASMIE_FUNC_END asmie_vec_dot_q8_0_q8_0_rvv

/* ----------------------------------------------------------------------------
 * 5. vec_dot_q4_0_q8_0 (VLA split-half nibble unpack + widening MAC)
 *    void asmie_vec_dot_q4_0_q8_0_rvv(float *out, const void *w, const void *x_q8, size_t n)
 *      a0 = out, a1 = w, a2 = x_q8, a3 = n
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_0_q8_0_rvv
    ASMIE_RV_PROLOGUE 4, 1, 0
    beqz    a0, .L_vdq4_ret
    srli    s0, a3, 5                   /* nb = n / 32 */
    fmv.w.x ft5, zero
    beqz    s0, .L_vdq4_store
    beqz    a1, .L_vdq4_store
    beqz    a2, .L_vdq4_store

    mv      s1, a1
    mv      s2, a2

ASMIE_ALIGN_LOOP
.L_vdq4_blk:
    lhu     t0, ASMIE_OFF_Q4_0_D(s1)
    call    asmie_rv_f16_to_f32
    fmv.s   ft1, ft0
    lhu     t0, ASMIE_OFF_Q8_0_D(s2)
    call    asmie_rv_f16_to_f32
    fmul.s  ft1, ft1, ft0               /* ft1 = d_w * d_x */

    addi    t5, s1, ASMIE_OFF_Q4_0_QS   /* 16 packed nibble bytes */
    addi    t6, s2, ASMIE_OFF_Q8_0_QS   /* x[0..15] */
    addi    t4, t6, 16                  /* x[16..31] */
    li      s3, 16
    vsetvli t0, s3, e32, m1, ta, ma
    vmv.s.x v0, zero

.L_vdq4_inner:
    vsetvli t0, s3, e8, m1, ta, ma
    vle8.v  v4, (t5)
    vand.vi v5, v4, 0x0F                /* lo nibbles [0..15] */
    vadd.vi v5, v5, -8                  /* signed [-8..+7] */
    vsrl.vi v6, v4, 4                   /* hi nibbles [0..15] */
    vadd.vi v6, v6, -8                  /* signed [-8..+7] */
    vle8.v  v7, (t6)                    /* x[0..vl-1] */
    vle8.v  v8, (t4)                    /* x[16..16+vl-1] */
    vwmul.vv  v10, v5, v7               /* e16, m2: lo * x_lo */
    vwmacc.vv v10, v6, v8               /* e16, m2: += hi * x_hi (max 2032 << 32767) */
    vsetvli zero, t0, e16, m2, ta, ma
    vwredsum.vs v0, v10, v0             /* e32 scalar sum */
    add     t5, t5, t0
    add     t6, t6, t0
    add     t4, t4, t0
    sub     s3, s3, t0
    bnez    s3, .L_vdq4_inner

    /* Restore SEW=32 before vmv.x.s so all 32 bits of v0[0] are extracted! */
    li      t0, 1
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.x.s t2, v0
    fcvt.s.w ft2, t2
    fmadd.s ft5, ft2, ft1, ft5

    addi    s1, s1, ASMIE_SIZEOF_BLOCK_Q4_0
    addi    s2, s2, ASMIE_SIZEOF_BLOCK_Q8_0
    addi    s0, s0, -1
    bnez    s0, .L_vdq4_blk

.L_vdq4_store:
    fsw     ft5, 0(a0)
.L_vdq4_ret:
    ASMIE_RV_EPILOGUE 4, 1, 0
ASMIE_FUNC_END asmie_vec_dot_q4_0_q8_0_rvv

/* ----------------------------------------------------------------------------
 * 6. gemv_tq1_58_lut (16x128 T-MAC Register-LUT GEMV via vrgather.vv!)
 *    void asmie_gemv_tq1_58_lut_rvv(float *y, const void *w_tiles, const void *lut,
 *                                   size_t m, size_t k)
 *      a0 = y, a1 = w_tiles, a2 = lut, a3 = m, a4 = k
 *
 *    Zero multiplications in the inner loop! Uses 16-byte register LUT lookup
 *    `vrgather.vv` + signed widening `vwadd.wv` into exact int16 accumulators.
 *    Local stack (64B): float row_scales[16] for decoded tile->d[0..rcnt-1].
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_tq1_58_lut_rvv
    ASMIE_RV_PROLOGUE 8, 1, 64
    beqz    a0, .L_tq_done
    beqz    a3, .L_tq_done
    srli    s0, a4, 7                   /* s0 = nb = k / 128 */
    beqz    s0, .L_tq_zero_y
    beqz    a1, .L_tq_zero_y
    beqz    a2, .L_tq_zero_y

    mv      s1, a0                      /* cur y ptr */
    mv      s2, a1                      /* cur tile ptr */
    mv      s3, a2                      /* lut base ptr */
    mv      s4, a3                      /* remaining m */

.L_tq_strip:
    /* rcnt = min(16, remaining m) */
    li      s5, 16
    bltu    s4, s5, .L_tq_tail_rcnt
    j       .L_tq_rcnt_ok
.L_tq_tail_rcnt:
    mv      s5, s4
.L_tq_rcnt_ok:

    /* Zero float32 row accumulators v0 (e32, m4: up to 16 floats) */
    vsetvli t0, s5, e32, m4, ta, ma
    vmv.v.i v0, 0

    mv      s6, s0                      /* kb = nb */
    mv      s7, s3                      /* cur lut_blk ptr */

ASMIE_ALIGN_LOOP
.L_tq_kb_loop:
    /* Zero int16 tile accumulators v4 (e16, m2: up to 16 rows) */
    vsetvli t0, s5, e16, m2, ta, ma
    vmv.v.i v4, 0

    addi    t5, s2, ASMIE_OFF_TQ1_58_TILE_QS /* tile->qs[0] */
    mv      t6, s7                           /* lut->lut[0] */
    li      t4, 16                           /* 16 groups of 4 pairs = 64 pairs */

ASMIE_ALIGN_LOOP
.L_tq_g16:
    /* Load 4 x 16B register LUTs (pairs 4g, 4g+1, 4g+2, 4g+3) */
    li      t1, 16
    vsetvli zero, t1, e8, m1, ta, ma
    vle8.v  v8,  (t6)                   /* lut[4g]   */
    addi    t2, t6, 16
    vle8.v  v9,  (t2)                   /* lut[4g+1] */
    addi    t2, t6, 32
    vle8.v  v10, (t2)                   /* lut[4g+2] */
    addi    t2, t6, 48
    vle8.v  v11, (t2)                   /* lut[4g+3] */

    /* Load rcnt weight bytes for pairs (4g, 4g+2) and (4g+1, 4g+3) */
    vsetvli zero, s5, e8, m1, ta, ma
    vle8.v  v12, (t5)                   /* qs[g][0..rcnt-1] */
    addi    t2, t5, 16
    vle8.v  v13, (t2)                   /* qs[g][16..16+rcnt-1] */

    vand.vi v14, v12, 0x0F              /* idx pair 4g   */
    vsrl.vi v15, v12, 4                 /* idx pair 4g+2 */
    vand.vi v16, v13, 0x0F              /* idx pair 4g+1 */
    vsrl.vi v17, v13, 4                 /* idx pair 4g+3 */

    /* Parallel Register-LUT Lookups (ZERO multiplications!) */
    vrgather.vv v18, v8,  v14           /* signed int8 lookup pair 4g   */
    vrgather.vv v19, v10, v15           /* signed int8 lookup pair 4g+2 */
    vrgather.vv v20, v9,  v16           /* signed int8 lookup pair 4g+1 */
    vrgather.vv v21, v11, v17           /* signed int8 lookup pair 4g+3 */

    /* Exact signed widening int8 -> int16 accumulation (max 8064 < 32767) */
    vwadd.wv v4, v4, v18
    vwadd.wv v4, v4, v19
    vwadd.wv v4, v4, v20
    vwadd.wv v4, v4, v21

    addi    t5, t5, 32
    addi    t6, t6, 64
    addi    t4, t4, -1
    bnez    t4, .L_tq_g16

    /* Block epilogue: decode rcnt FP16 tile->d[r] * lut->d into [sp+0..63] */
    flw     ft5, ASMIE_OFF_TQ1_58_LUT_D(s7)
    li      t5, 0
    mv      t6, s2                      /* &tile->d[0] */
.L_tq_dec_scales:
    lhu     t0, 0(t6)
    call    asmie_rv_f16_to_f32
    fmul.s  ft0, ft0, ft5
    slli    t1, t5, 2
    add     t1, sp, t1
    fsw     ft0, 0(t1)
    addi    t6, t6, 2
    addi    t5, t5, 1
    bltu    t5, s5, .L_tq_dec_scales

    /* Widen int16 (v4, e16,m2) -> int32 (v8, e32,m4) -> f32 & FMA into v0 */
    vsetvli zero, s5, e32, m4, ta, ma
    vsext.vf2 v8, v4
    vfcvt.f.x.v v8, v8
    vle32.v v12, (sp)
    vfmacc.vv v0, v8, v12

    addi    s2, s2, ASMIE_SIZEOF_TILE_TQ1_58
    addi    s7, s7, ASMIE_SIZEOF_LUT_TQ1_58
    addi    s6, s6, -1
    bnez    s6, .L_tq_kb_loop

    /* Store exactly rcnt floats to y */
    vsetvli zero, s5, e32, m4, ta, ma
    vse32.v v0, (s1)

    slli    t1, s5, 2
    add     s1, s1, t1
    sub     s4, s4, s5
    bnez    s4, .L_tq_strip
    j       .L_tq_done

.L_tq_zero_y:
    mv      t2, a0
    mv      t3, a3
.L_tq_zero_loop:
    sw      zero, 0(t2)
    addi    t2, t2, 4
    addi    t3, t3, -1
    bnez    t3, .L_tq_zero_loop

.L_tq_done:
    ASMIE_RV_EPILOGUE 8, 1, 64
ASMIE_FUNC_END asmie_gemv_tq1_58_lut_rvv

/* ----------------------------------------------------------------------------
 * 7. rmsnorm_f32 (VLA 2-pass RMSNorm)
 *    void asmie_rmsnorm_f32_rvv(float *out, const float *x, const float *w,
 *                               size_t n, float eps)
 *      a0 = out, a1 = x, a2 = w, a3 = n, fa0 (or a4) = eps
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_rmsnorm_f32_rvv
    beqz    a0, .L_rms_done
    beqz    a1, .L_rms_done
    beqz    a3, .L_rms_done
    ASMIE_RV_LOAD_F32_ARG5 ft1          /* ft1 = eps */

    /* Pass 1: sum of squares */
    mv      t2, a1                      /* x ptr */
    mv      t3, a3                      /* remaining n */
    vsetvli t0, zero, e32, m4, ta, ma
    vmv.v.i v0, 0

ASMIE_ALIGN_LOOP
.L_rms_p1:
    vsetvli t0, t3, e32, m4, tu, ma
    vle32.v v4, (t2)
    vfmacc.vv v0, v4, v4
    slli    t1, t0, 2
    add     t2, t2, t1
    sub     t3, t3, t0
    bnez    t3, .L_rms_p1

    vsetvli t0, a3, e32, m4, ta, ma
    vmv.s.x v8, zero
    vfredusum.vs v8, v0, v8
    vfmv.f.s ft0, v8                    /* ss */

#if ASMIE_HAVE_RV64
    fcvt.s.lu ft2, a3                   /* (float)n (RV64) */
#else
    fcvt.s.wu ft2, a3                   /* (float)n (RV32) */
#endif
    fdiv.s  ft0, ft0, ft2               /* ss / n */
    fadd.s  ft0, ft0, ft1               /* mean_sq + eps */
    fmv.w.x ft3, zero                   /* 0.0f */
    fle.s   t4, ft0, ft3                /* mean_sq + eps <= 0.0f? (false for NaN) */
    bnez    t4, .L_rms_zero_inv
    fsqrt.s ft0, ft0
    li      t4, 0x3F800000
    fmv.w.x ft3, t4                     /* 1.0f */
    fdiv.s  ft0, ft3, ft0               /* inv_rms = 1.0f / sqrt(mean_sq + eps) */
    j       .L_rms_p2_start
.L_rms_zero_inv:
    fmv.w.x ft0, zero                   /* inv_rms = 0.0f when mean_sq + eps <= 0 */
.L_rms_p2_start:

    /* Pass 2: out[i] = x[i] * inv_rms * (w ? w[i] : 1.0f) */
    mv      t2, a1
    mv      t3, a3
    mv      t4, a0
    beqz    a2, .L_rms_p2_now

    mv      t5, a2
ASMIE_ALIGN_LOOP
.L_rms_p2_w:
    vsetvli t0, t3, e32, m4, ta, ma
    vle32.v v4, (t2)
    vle32.v v8, (t5)
    vfmul.vf v4, v4, ft0
    vfmul.vv v4, v4, v8
    vse32.v v4, (t4)
    slli    t1, t0, 2
    add     t2, t2, t1
    add     t5, t5, t1
    add     t4, t4, t1
    sub     t3, t3, t0
    bnez    t3, .L_rms_p2_w
    ret

ASMIE_ALIGN_LOOP
.L_rms_p2_now:
    vsetvli t0, t3, e32, m4, ta, ma
    vle32.v v4, (t2)
    vfmul.vf v4, v4, ft0
    vse32.v v4, (t4)
    slli    t1, t0, 2
    add     t2, t2, t1
    add     t4, t4, t1
    sub     t3, t3, t0
    bnez    t3, .L_rms_p2_now

.L_rms_done:
    ret
ASMIE_FUNC_END asmie_rmsnorm_f32_rvv

/* ----------------------------------------------------------------------------
 * 8. vec_add_f32 (VLA elementwise float32 addition)
 *    void asmie_vec_add_f32_rvv(float *dst, const float *a, const float *b, size_t n)
 *      a0 = dst, a1 = a, a2 = b, a3 = n
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_add_f32_rvv
    beqz    a0, .L_va_done
    beqz    a1, .L_va_done
    beqz    a2, .L_va_done
    beqz    a3, .L_va_done

ASMIE_ALIGN_LOOP
.L_va_loop:
    vsetvli t0, a3, e32, m4, ta, ma
    vle32.v v0, (a1)
    vle32.v v4, (a2)
    vfadd.vv v0, v0, v4
    vse32.v v0, (a0)
    slli    t1, t0, 2
    add     a0, a0, t1
    add     a1, a1, t1
    add     a2, a2, t1
    sub     a3, a3, t0
    bnez    a3, .L_va_loop

.L_va_done:
    ret
ASMIE_FUNC_END asmie_vec_add_f32_rvv

#endif /* ASMIE_HAVE_RVV */

ASMIE_FILE_FOOTER

#endif /* ASMIE_ARCH_RISCV */
