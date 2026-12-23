;; ============================================================================
;; ASMIE (Assembly Inference Engine) - WebAssembly SIMD128 Assembly Module
;; File: src/kernels/wasm/wasm_simd128.wat
;;
;; Stand-alone WebAssembly Text Format (WAT) SIMD128 microkernel module matching
;; the frozen `asmie_kops_t` ABI over bounded 32-bit linear memory (max 4 GiB):
;;   - asmie_vec_dot_f32_wasm         (4-wide f32x4 2x unrolled dot product)
;;   - asmie_gemv_f32_wasm            (4-row unrolled f32x4 GEMV + tail rows)
;;   - asmie_vec_dot_q8_0_q8_0_wasm   (i32x4.dot_i16x8_s exact int8 dot)
;;   - asmie_vec_dot_q4_0_q8_0_wasm   (split-half nibble unpack + i32x4.dot_i16x8_s)
;;   - asmie_gemv_tq1_58_lut_wasm     (16-row T-MAC register-LUT i8x16.swizzle!)
;;   - asmie_rmsnorm_f32_wasm         (2-pass f32x4 RMSNorm)
;;   - asmie_swiglu_f32_wasm          (4-wide Cody-Waite degree-6 expf SwiGLU)
;;
;; Assemble with: wat2wasm --enable-simd wasm_simd128.wat -o wasm_simd128.wasm
;; ============================================================================

(module
  (memory (export "memory") 1 65536)

  ;; --------------------------------------------------------------------------
  ;; Helper: Horizontal sum of f32x4 -> f32
  ;; --------------------------------------------------------------------------
  (func $hsum_f32x4 (param $v v128) (result f32)
    (local $s1 v128)
    (local.set $s1
      (f32x4.add
        (local.get $v)
        (i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7
          (local.get $v) (local.get $v))))
    (f32x4.extract_lane 0
      (f32x4.add
        (local.get $s1)
        (i8x16.shuffle 4 5 6 7 0 1 2 3 12 13 14 15 8 9 10 11
          (local.get $s1) (local.get $s1))))
  )

  ;; --------------------------------------------------------------------------
  ;; Helper: IEEE-754 binary16 (u16 in i32) -> f32
  ;; --------------------------------------------------------------------------
  (func $f16_to_f32 (param $h i32) (result f32)
    (local $sign i32)
    (local $exp i32)
    (local $mant i32)

    (local.set $sign (i32.shl (i32.and (local.get $h) (i32.const 0x8000)) (i32.const 16)))
    (local.set $exp  (i32.and (i32.shr_u (local.get $h) (i32.const 10)) (i32.const 0x1F)))
    (local.set $mant (i32.and (local.get $h) (i32.const 0x03FF)))

    (if (i32.eqz (local.get $exp))
      (then
        (if (i32.eqz (local.get $mant))
          (then (return (f32.reinterpret_i32 (local.get $sign))))
        )
        (local.set $exp (i32.const 1))
        (block $norm_done
          (loop $norm_loop
            (br_if $norm_done (i32.and (local.get $mant) (i32.const 0x0400)))
            (local.set $mant (i32.shl (local.get $mant) (i32.const 1)))
            (local.set $exp  (i32.sub (local.get $exp) (i32.const 1)))
            (br $norm_loop)
          )
        )
        (local.set $mant (i32.and (local.get $mant) (i32.const 0x03FF)))
        (return
          (f32.reinterpret_i32
            (i32.or (local.get $sign)
              (i32.or
                (i32.shl (i32.add (local.get $exp) (i32.const 112)) (i32.const 23))
                (i32.shl (local.get $mant) (i32.const 13))))))
      )
    )
    (if (i32.eq (local.get $exp) (i32.const 31))
      (then
        (return
          (f32.reinterpret_i32
            (i32.or (local.get $sign)
              (i32.or (i32.const 0x7F800000)
                (i32.shl (local.get $mant) (i32.const 13))))))
      )
    )
    (f32.reinterpret_i32
      (i32.or (local.get $sign)
        (i32.or
          (i32.shl (i32.add (local.get $exp) (i32.const 112)) (i32.const 23))
          (i32.shl (local.get $mant) (i32.const 13)))))
  )

  ;; --------------------------------------------------------------------------
  ;; Helper: 4-wide Cody-Waite Degree-6 expf(v128) (max <= 2 ULP)
  ;; Exact IEEE-754 constants from docs/RESEARCH.md §5.1
  ;; --------------------------------------------------------------------------
  (func $fast_expf_v128 (param $x v128) (result v128)
    (local $lo v128)
    (local $xc v128)
    (local $kf v128)
    (local $ki v128)
    (local $r  v128)
    (local $p  v128)
    (local $scale v128)
    (local $under v128)

    (local.set $lo (v128.const i32x4 0xC2AEAC50 0xC2AEAC50 0xC2AEAC50 0xC2AEAC50))
    (local.set $under (f32x4.lt (local.get $x) (local.get $lo)))
    (local.set $xc
      (f32x4.pmin
        (f32x4.pmax (local.get $x) (local.get $lo))
        (v128.const i32x4 0x42B0C0A5 0x42B0C0A5 0x42B0C0A5 0x42B0C0A5)))
    (local.set $kf
      (f32x4.nearest
        (f32x4.mul (local.get $xc)
          (v128.const i32x4 0x3FB8AA3B 0x3FB8AA3B 0x3FB8AA3B 0x3FB8AA3B))))
    (local.set $ki
      (i32x4.min_s
        (i32x4.max_s (i32x4.trunc_sat_f32x4_s (local.get $kf))
          (v128.const i32x4 -126 -126 -126 -126))
        (v128.const i32x4 127 127 127 127)))

    ;; Cody-Waite split range reduction r = (xc - kf*LN2_HI) - kf*LN2_LO
    (local.set $r
      (f32x4.sub (local.get $xc)
        (f32x4.mul (local.get $kf)
          (v128.const i32x4 0x3F317200 0x3F317200 0x3F317200 0x3F317200))))
    (local.set $r
      (f32x4.sub (local.get $r)
        (f32x4.mul (local.get $kf)
          (v128.const i32x4 0x35BFBE8E 0x35BFBE8E 0x35BFBE8E 0x35BFBE8E))))

    ;; Degree-6 Horner polynomial
    (local.set $p
      (f32x4.add
        (f32x4.mul (v128.const i32x4 0x3AB60B61 0x3AB60B61 0x3AB60B61 0x3AB60B61) (local.get $r))
        (v128.const i32x4 0x3C088889 0x3C088889 0x3C088889 0x3C088889)))
    (local.set $p
      (f32x4.add
        (f32x4.mul (local.get $p) (local.get $r))
        (v128.const i32x4 0x3D2AAAAB 0x3D2AAAAB 0x3D2AAAAB 0x3D2AAAAB)))
    (local.set $p
      (f32x4.add
        (f32x4.mul (local.get $p) (local.get $r))
        (v128.const i32x4 0x3E2AAAAB 0x3E2AAAAB 0x3E2AAAAB 0x3E2AAAAB)))
    (local.set $p
      (f32x4.add
        (f32x4.mul (local.get $p) (local.get $r))
        (v128.const i32x4 0x3F000000 0x3F000000 0x3F000000 0x3F000000)))
    (local.set $p
      (f32x4.add
        (f32x4.mul (local.get $p) (local.get $r))
        (v128.const f32x4 1.0 1.0 1.0 1.0)))
    (local.set $p
      (f32x4.add
        (f32x4.mul (local.get $p) (local.get $r))
        (v128.const f32x4 1.0 1.0 1.0 1.0)))

    ;; Scale by 2^k via IEEE-754 exponent bit injection ((ki + 127) << 23)
    ;; and flush x < -87.33654475f cleanly to exact +0.0f (NaN passes through!)
    (local.set $scale
      (i32x4.shl
        (i32x4.add (local.get $ki) (v128.const i32x4 127 127 127 127))
        (i32.const 23)))
    (v128.andnot (f32x4.mul (local.get $p) (local.get $scale)) (local.get $under))
  )

  ;; --------------------------------------------------------------------------
  ;; 1. vec_dot_f32(out: i32, w: i32, x: i32, n: i32)
  ;; --------------------------------------------------------------------------
  (func $vec_dot_f32 (export "asmie_vec_dot_f32_wasm")
    (param $out i32) (param $w i32) (param $x i32) (param $n i32)
    (local $i i32)
    (local $off i32)
    (local $acc0 v128)
    (local $acc1 v128)
    (local $sum f32)

    (local.set $acc0 (v128.const f32x4 0.0 0.0 0.0 0.0))
    (local.set $acc1 (v128.const f32x4 0.0 0.0 0.0 0.0))

    (block $v8_done
      (loop $v8_loop
        (br_if $v8_done (i32.gt_u (i32.add (local.get $i) (i32.const 8)) (local.get $n)))
        (local.set $off (i32.shl (local.get $i) (i32.const 2)))
        (local.set $acc0
          (f32x4.add (local.get $acc0)
            (f32x4.mul
              (v128.load (i32.add (local.get $w) (local.get $off)))
              (v128.load (i32.add (local.get $x) (local.get $off))))))
        (local.set $acc1
          (f32x4.add (local.get $acc1)
            (f32x4.mul
              (v128.load offset=16 (i32.add (local.get $w) (local.get $off)))
              (v128.load offset=16 (i32.add (local.get $x) (local.get $off))))))
        (local.set $i (i32.add (local.get $i) (i32.const 8)))
        (br $v8_loop)
      )
    )

    (block $v4_done
      (loop $v4_loop
        (br_if $v4_done (i32.gt_u (i32.add (local.get $i) (i32.const 4)) (local.get $n)))
        (local.set $off (i32.shl (local.get $i) (i32.const 2)))
        (local.set $acc0
          (f32x4.add (local.get $acc0)
            (f32x4.mul
              (v128.load (i32.add (local.get $w) (local.get $off)))
              (v128.load (i32.add (local.get $x) (local.get $off))))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $v4_loop)
      )
    )

    (local.set $sum (call $hsum_f32x4 (f32x4.add (local.get $acc0) (local.get $acc1))))

    (block $tail_done
      (loop $tail_loop
        (br_if $tail_done (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $off (i32.shl (local.get $i) (i32.const 2)))
        (local.set $sum
          (f32.add (local.get $sum)
            (f32.mul
              (f32.load (i32.add (local.get $w) (local.get $off)))
              (f32.load (i32.add (local.get $x) (local.get $off))))))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $tail_loop)
      )
    )

    (f32.store (local.get $out) (local.get $sum))
  )

  ;; --------------------------------------------------------------------------
  ;; 2. gemv_f32(y: i32, w: i32, x: i32, m: i32, k: i32)
  ;;    4-row unrolled f32x4 GEMV (loads x once per 4 weight rows) + tail rows
  ;; --------------------------------------------------------------------------
  (func $gemv_f32 (export "asmie_gemv_f32_wasm")
    (param $y i32) (param $w i32) (param $x i32) (param $m i32) (param $k i32)
    (local $r i32)
    (local $j i32)
    (local $off i32)
    (local $row_bytes i32)
    (local $w0 i32) (local $w1 i32) (local $w2 i32) (local $w3 i32)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128)
    (local $xv v128)
    (local $s0 f32) (local $s1 f32) (local $s2 f32) (local $s3 f32)
    (local $xf f32)

    (local.set $row_bytes (i32.shl (local.get $k) (i32.const 2)))

    (block $r4_done
      (loop $r4_loop
        (br_if $r4_done (i32.gt_u (i32.add (local.get $r) (i32.const 4)) (local.get $m)))
        (local.set $w0 (i32.add (local.get $w) (i32.mul (local.get $r) (local.get $row_bytes))))
        (local.set $w1 (i32.add (local.get $w0) (local.get $row_bytes)))
        (local.set $w2 (i32.add (local.get $w1) (local.get $row_bytes)))
        (local.set $w3 (i32.add (local.get $w2) (local.get $row_bytes)))
        (local.set $a0 (v128.const f32x4 0.0 0.0 0.0 0.0))
        (local.set $a1 (v128.const f32x4 0.0 0.0 0.0 0.0))
        (local.set $a2 (v128.const f32x4 0.0 0.0 0.0 0.0))
        (local.set $a3 (v128.const f32x4 0.0 0.0 0.0 0.0))
        (local.set $j (i32.const 0))

        (block $k4_done
          (loop $k4_loop
            (br_if $k4_done (i32.gt_u (i32.add (local.get $j) (i32.const 4)) (local.get $k)))
            (local.set $off (i32.shl (local.get $j) (i32.const 2)))
            (local.set $xv (v128.load (i32.add (local.get $x) (local.get $off))))
            (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul (v128.load (i32.add (local.get $w0) (local.get $off))) (local.get $xv))))
            (local.set $a1 (f32x4.add (local.get $a1) (f32x4.mul (v128.load (i32.add (local.get $w1) (local.get $off))) (local.get $xv))))
            (local.set $a2 (f32x4.add (local.get $a2) (f32x4.mul (v128.load (i32.add (local.get $w2) (local.get $off))) (local.get $xv))))
            (local.set $a3 (f32x4.add (local.get $a3) (f32x4.mul (v128.load (i32.add (local.get $w3) (local.get $off))) (local.get $xv))))
            (local.set $j (i32.add (local.get $j) (i32.const 4)))
            (br $k4_loop)
          )
        )

        (local.set $s0 (call $hsum_f32x4 (local.get $a0)))
        (local.set $s1 (call $hsum_f32x4 (local.get $a1)))
        (local.set $s2 (call $hsum_f32x4 (local.get $a2)))
        (local.set $s3 (call $hsum_f32x4 (local.get $a3)))

        (block $kt_done
          (loop $kt_loop
            (br_if $kt_done (i32.ge_u (local.get $j) (local.get $k)))
            (local.set $off (i32.shl (local.get $j) (i32.const 2)))
            (local.set $xf (f32.load (i32.add (local.get $x) (local.get $off))))
            (local.set $s0 (f32.add (local.get $s0) (f32.mul (f32.load (i32.add (local.get $w0) (local.get $off))) (local.get $xf))))
            (local.set $s1 (f32.add (local.get $s1) (f32.mul (f32.load (i32.add (local.get $w1) (local.get $off))) (local.get $xf))))
            (local.set $s2 (f32.add (local.get $s2) (f32.mul (f32.load (i32.add (local.get $w2) (local.get $off))) (local.get $xf))))
            (local.set $s3 (f32.add (local.get $s3) (f32.mul (f32.load (i32.add (local.get $w3) (local.get $off))) (local.get $xf))))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $kt_loop)
          )
        )

        (local.set $off (i32.add (local.get $y) (i32.shl (local.get $r) (i32.const 2))))
        (f32.store offset=0  (local.get $off) (local.get $s0))
        (f32.store offset=4  (local.get $off) (local.get $s1))
        (f32.store offset=8  (local.get $off) (local.get $s2))
        (f32.store offset=12 (local.get $off) (local.get $s3))
        (local.set $r (i32.add (local.get $r) (i32.const 4)))
        (br $r4_loop)
      )
    )

    ;; Tail rows (m % 4)
    (block $r1_done
      (loop $r1_loop
        (br_if $r1_done (i32.ge_u (local.get $r) (local.get $m)))
        (call $vec_dot_f32
          (i32.add (local.get $y) (i32.shl (local.get $r) (i32.const 2)))
          (i32.add (local.get $w) (i32.mul (local.get $r) (local.get $row_bytes)))
          (local.get $x)
          (local.get $k))
        (local.set $r (i32.add (local.get $r) (i32.const 1)))
        (br $r1_loop)
      )
    )
  )

  ;; --------------------------------------------------------------------------
  ;; 3. vec_dot_q8_0_q8_0(out: i32, w: i32, x_q8: i32, n: i32)
  ;;    Uses i32x4.dot_i16x8_s on sign-extended int8x16 lanes (34B Q8_0 blocks)
  ;; --------------------------------------------------------------------------
  (func $vec_dot_q8_0_q8_0 (export "asmie_vec_dot_q8_0_q8_0_wasm")
    (param $out i32) (param $w i32) (param $x i32) (param $n i32)
    (local $nb i32)
    (local $b i32)
    (local $wp i32)
    (local $xp i32)
    (local $w0 v128) (local $w1 v128)
    (local $x0 v128) (local $x1 v128)
    (local $acc v128)
    (local $isum i32)
    (local $sum f32)

    (local.set $nb (i32.shr_u (local.get $n) (i32.const 5)))
    (local.set $wp (local.get $w))
    (local.set $xp (local.get $x))
    (local.set $sum (f32.const 0.0))

    (block $q8_done
      (loop $q8_loop
        (br_if $q8_done (i32.ge_u (local.get $b) (local.get $nb)))
        (local.set $w0 (v128.load offset=2  (local.get $wp)))
        (local.set $w1 (v128.load offset=18 (local.get $wp)))
        (local.set $x0 (v128.load offset=2  (local.get $xp)))
        (local.set $x1 (v128.load offset=18 (local.get $xp)))

        (local.set $acc
          (i32x4.add
            (i32x4.add
              (i32x4.dot_i16x8_s
                (i16x8.extend_low_i8x16_s (local.get $w0))
                (i16x8.extend_low_i8x16_s (local.get $x0)))
              (i32x4.dot_i16x8_s
                (i16x8.extend_high_i8x16_s (local.get $w0))
                (i16x8.extend_high_i8x16_s (local.get $x0))))
            (i32x4.add
              (i32x4.dot_i16x8_s
                (i16x8.extend_low_i8x16_s (local.get $w1))
                (i16x8.extend_low_i8x16_s (local.get $x1)))
              (i32x4.dot_i16x8_s
                (i16x8.extend_high_i8x16_s (local.get $w1))
                (i16x8.extend_high_i8x16_s (local.get $x1))))))

        (local.set $isum
          (i32.add
            (i32.add (i32x4.extract_lane 0 (local.get $acc))
                     (i32x4.extract_lane 1 (local.get $acc)))
            (i32.add (i32x4.extract_lane 2 (local.get $acc))
                     (i32x4.extract_lane 3 (local.get $acc)))))

        (local.set $sum
          (f32.add (local.get $sum)
            (f32.mul (f32.convert_i32_s (local.get $isum))
              (f32.mul
                (call $f16_to_f32 (i32.load16_u (local.get $wp)))
                (call $f16_to_f32 (i32.load16_u (local.get $xp)))))))

        (local.set $wp (i32.add (local.get $wp) (i32.const 34)))
        (local.set $xp (i32.add (local.get $xp) (i32.const 34)))
        (local.set $b  (i32.add (local.get $b) (i32.const 1)))
        (br $q8_loop)
      )
    )

    (f32.store (local.get $out) (local.get $sum))
  )

  ;; --------------------------------------------------------------------------
  ;; 3b. vec_dot_q4_0_q8_0(out: i32, w: i32, x_q8: i32, n: i32)
  ;;     Split-half Q4_0 nibble unpack (bias -8) + i32x4.dot_i16x8_s
  ;;     asmie_block_q4_0_t = 18B (d@0, qs[16]@2), asmie_block_q8_0_t = 34B
  ;; --------------------------------------------------------------------------
  (func $vec_dot_q4_0_q8_0 (export "asmie_vec_dot_q4_0_q8_0_wasm")
    (param $out i32) (param $w i32) (param $x i32) (param $n i32)
    (local $nb i32)
    (local $b i32)
    (local $wp i32)
    (local $xp i32)
    (local $mask0f v128)
    (local $bias8 v128)
    (local $qb v128)
    (local $wlo v128) (local $whi v128)
    (local $x0 v128) (local $x1 v128)
    (local $acc v128)
    (local $isum i32)
    (local $sum f32)

    (local.set $nb (i32.shr_u (local.get $n) (i32.const 5)))
    (local.set $wp (local.get $w))
    (local.set $xp (local.get $x))
    (local.set $mask0f (v128.const i8x16 15 15 15 15 15 15 15 15 15 15 15 15 15 15 15 15))
    (local.set $bias8  (v128.const i8x16 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8))
    (local.set $sum (f32.const 0.0))

    (block $q4_done
      (loop $q4_loop
        (br_if $q4_done (i32.ge_u (local.get $b) (local.get $nb)))
        (local.set $qb  (v128.load offset=2  (local.get $wp)))
        (local.set $x0  (v128.load offset=2  (local.get $xp)))
        (local.set $x1  (v128.load offset=18 (local.get $xp)))
        (local.set $wlo (i8x16.sub (v128.and (local.get $qb) (local.get $mask0f)) (local.get $bias8)))
        (local.set $whi (i8x16.sub (i8x16.shr_u (local.get $qb) (i32.const 4)) (local.get $bias8)))

        (local.set $acc
          (i32x4.add
            (i32x4.add
              (i32x4.dot_i16x8_s
                (i16x8.extend_low_i8x16_s (local.get $wlo))
                (i16x8.extend_low_i8x16_s (local.get $x0)))
              (i32x4.dot_i16x8_s
                (i16x8.extend_high_i8x16_s (local.get $wlo))
                (i16x8.extend_high_i8x16_s (local.get $x0))))
            (i32x4.add
              (i32x4.dot_i16x8_s
                (i16x8.extend_low_i8x16_s (local.get $whi))
                (i16x8.extend_low_i8x16_s (local.get $x1)))
              (i32x4.dot_i16x8_s
                (i16x8.extend_high_i8x16_s (local.get $whi))
                (i16x8.extend_high_i8x16_s (local.get $x1))))))

        (local.set $isum
          (i32.add
            (i32.add (i32x4.extract_lane 0 (local.get $acc))
                     (i32x4.extract_lane 1 (local.get $acc)))
            (i32.add (i32x4.extract_lane 2 (local.get $acc))
                     (i32x4.extract_lane 3 (local.get $acc)))))

        (local.set $sum
          (f32.add (local.get $sum)
            (f32.mul (f32.convert_i32_s (local.get $isum))
              (f32.mul
                (call $f16_to_f32 (i32.load16_u (local.get $wp)))
                (call $f16_to_f32 (i32.load16_u (local.get $xp)))))))

        (local.set $wp (i32.add (local.get $wp) (i32.const 18)))
        (local.set $xp (i32.add (local.get $xp) (i32.const 34)))
        (local.set $b  (i32.add (local.get $b) (i32.const 1)))
        (br $q4_loop)
      )
    )

    (f32.store (local.get $out) (local.get $sum))
  )

  ;; --------------------------------------------------------------------------
  ;; 4. gemv_tq1_58_lut(y: i32, w_tiles: i32, lut: i32, m: i32, k: i32)
  ;;    16x128 T-MAC Register-LUT GEMV via i8x16.swizzle (ZERO multiplications!)
  ;;    asmie_tile_tq1_58_t = 544B (d[16]@0, qs[16][32]@32)
  ;;    asmie_lut_block_tq1_58_t = 1056B (lut[64][16]@0, d@1024)
  ;; --------------------------------------------------------------------------
  (func $gemv_tq1_58_lut (export "asmie_gemv_tq1_58_lut_wasm")
    (param $y i32) (param $w_tiles i32) (param $lut i32) (param $m i32) (param $k i32)
    (local $nb i32)
    (local $row0 i32)
    (local $rcnt i32)
    (local $kb i32)
    (local $g i32)
    (local $tile_p i32)
    (local $lut_p i32)
    (local $qs_p i32)
    (local $lp i32)
    (local $mask0f v128)
    (local $w0 v128) (local $w1 v128)
    (local $v0 v128) (local $v1 v128) (local $v2 v128) (local $v3 v128)
    (local $acc07 v128) (local $acc815 v128)
    (local $dx f32)
    (local $r i32)
    (local $y_ptr i32)
    (local $s16 i32)

    (local.set $nb (i32.shr_u (local.get $k) (i32.const 7)))
    (local.set $mask0f (v128.const i8x16 15 15 15 15 15 15 15 15 15 15 15 15 15 15 15 15))
    (local.set $tile_p (local.get $w_tiles))

    (block $strip_done
      (loop $strip_loop
        (br_if $strip_done (i32.ge_u (local.get $row0) (local.get $m)))

        ;; rcnt = min(16, m - row0)
        (local.set $rcnt (i32.sub (local.get $m) (local.get $row0)))
        (if (i32.gt_u (local.get $rcnt) (i32.const 16))
          (then (local.set $rcnt (i32.const 16)))
        )

        ;; Zero y[row0 .. row0 + rcnt - 1]
        (local.set $r (i32.const 0))
        (block $z_done
          (loop $z_loop
            (br_if $z_done (i32.ge_u (local.get $r) (local.get $rcnt)))
            (f32.store
              (i32.add (local.get $y) (i32.shl (i32.add (local.get $row0) (local.get $r)) (i32.const 2)))
              (f32.const 0.0))
            (local.set $r (i32.add (local.get $r) (i32.const 1)))
            (br $z_loop)
          )
        )

        (local.set $kb (i32.const 0))
        (local.set $lut_p (local.get $lut))

        (block $kb_done
          (loop $kb_loop
            (br_if $kb_done (i32.ge_u (local.get $kb) (local.get $nb)))
            (local.set $acc07  (v128.const i16x8 0 0 0 0 0 0 0 0))
            (local.set $acc815 (v128.const i16x8 0 0 0 0 0 0 0 0))
            (local.set $qs_p (i32.add (local.get $tile_p) (i32.const 32)))
            (local.set $lp (local.get $lut_p))
            (local.set $g (i32.const 0))

            (block $g_done
              (loop $g_loop
                (br_if $g_done (i32.ge_u (local.get $g) (i32.const 16)))
                (local.set $w0 (v128.load offset=0  (local.get $qs_p)))
                (local.set $w1 (v128.load offset=16 (local.get $qs_p)))

                ;; 64 parallel ternary MACs via 4 x i8x16.swizzle!
                (local.set $v0 (i8x16.swizzle (v128.load offset=0  (local.get $lp)) (v128.and (local.get $w0) (local.get $mask0f))))
                (local.set $v1 (i8x16.swizzle (v128.load offset=16 (local.get $lp)) (v128.and (local.get $w1) (local.get $mask0f))))
                (local.set $v2 (i8x16.swizzle (v128.load offset=32 (local.get $lp)) (i8x16.shr_u (local.get $w0) (i32.const 4))))
                (local.set $v3 (i8x16.swizzle (v128.load offset=48 (local.get $lp)) (i8x16.shr_u (local.get $w1) (i32.const 4))))

                ;; Exact overflow-free int8 -> int16 accumulation (max 8064 < 32767)
                (local.set $acc07
                  (i16x8.add (local.get $acc07)
                    (i16x8.add
                      (i16x8.add (i16x8.extend_low_i8x16_s (local.get $v0))
                                 (i16x8.extend_low_i8x16_s (local.get $v2)))
                      (i16x8.add (i16x8.extend_low_i8x16_s (local.get $v1))
                                 (i16x8.extend_low_i8x16_s (local.get $v3))))))
                (local.set $acc815
                  (i16x8.add (local.get $acc815)
                    (i16x8.add
                      (i16x8.add (i16x8.extend_high_i8x16_s (local.get $v0))
                                 (i16x8.extend_high_i8x16_s (local.get $v2)))
                      (i16x8.add (i16x8.extend_high_i8x16_s (local.get $v1))
                                 (i16x8.extend_high_i8x16_s (local.get $v3))))))

                (local.set $qs_p (i32.add (local.get $qs_p) (i32.const 32)))
                (local.set $lp   (i32.add (local.get $lp)   (i32.const 64)))
                (local.set $g    (i32.add (local.get $g)    (i32.const 1)))
                (br $g_loop)
              )
            )

            ;; Scale block totals by tile->d[r] * lut->d and accumulate into y[row0 + r]
            (local.set $dx (f32.load offset=1024 (local.get $lut_p)))
            (local.set $r (i32.const 0))
            (block $acc_done
              (loop $acc_loop
                (br_if $acc_done (i32.ge_u (local.get $r) (local.get $rcnt)))
                (local.set $s16
                  (if (result i32) (i32.lt_u (local.get $r) (i32.const 8))
                    (then
                      (if (result i32) (i32.lt_u (local.get $r) (i32.const 4))
                        (then
                          (if (result i32) (i32.lt_u (local.get $r) (i32.const 2))
                            (then (if (result i32) (i32.eqz (local.get $r))
                              (then (i16x8.extract_lane_s 0 (local.get $acc07)))
                              (else (i16x8.extract_lane_s 1 (local.get $acc07)))))
                            (else (if (result i32) (i32.eq (local.get $r) (i32.const 2))
                              (then (i16x8.extract_lane_s 2 (local.get $acc07)))
                              (else (i16x8.extract_lane_s 3 (local.get $acc07)))))))
                        (else
                          (if (result i32) (i32.lt_u (local.get $r) (i32.const 6))
                            (then (if (result i32) (i32.eq (local.get $r) (i32.const 4))
                              (then (i16x8.extract_lane_s 4 (local.get $acc07)))
                              (else (i16x8.extract_lane_s 5 (local.get $acc07)))))
                            (else (if (result i32) (i32.eq (local.get $r) (i32.const 6))
                              (then (i16x8.extract_lane_s 6 (local.get $acc07)))
                              (else (i16x8.extract_lane_s 7 (local.get $acc07)))))))))
                    (else
                      (if (result i32) (i32.lt_u (local.get $r) (i32.const 12))
                        (then
                          (if (result i32) (i32.lt_u (local.get $r) (i32.const 10))
                            (then (if (result i32) (i32.eq (local.get $r) (i32.const 8))
                              (then (i16x8.extract_lane_s 0 (local.get $acc815)))
                              (else (i16x8.extract_lane_s 1 (local.get $acc815)))))
                            (else (if (result i32) (i32.eq (local.get $r) (i32.const 10))
                              (then (i16x8.extract_lane_s 2 (local.get $acc815)))
                              (else (i16x8.extract_lane_s 3 (local.get $acc815)))))))
                        (else
                          (if (result i32) (i32.lt_u (local.get $r) (i32.const 14))
                            (then (if (result i32) (i32.eq (local.get $r) (i32.const 12))
                              (then (i16x8.extract_lane_s 4 (local.get $acc815)))
                              (else (i16x8.extract_lane_s 5 (local.get $acc815)))))
                            (else (if (result i32) (i32.eq (local.get $r) (i32.const 14))
                              (then (i16x8.extract_lane_s 6 (local.get $acc815)))
                              (else (i16x8.extract_lane_s 7 (local.get $acc815)))))))))))

                (local.set $y_ptr
                  (i32.add (local.get $y) (i32.shl (i32.add (local.get $row0) (local.get $r)) (i32.const 2))))
                (f32.store (local.get $y_ptr)
                  (f32.add
                    (f32.load (local.get $y_ptr))
                    (f32.mul
                      (f32.convert_i32_s (local.get $s16))
                      (f32.mul
                        (call $f16_to_f32 (i32.load16_u (i32.add (local.get $tile_p) (i32.shl (local.get $r) (i32.const 1)))))
                        (local.get $dx)))))
                (local.set $r (i32.add (local.get $r) (i32.const 1)))
                (br $acc_loop)
              )
            )

            (local.set $tile_p (i32.add (local.get $tile_p) (i32.const 544)))
            (local.set $lut_p  (i32.add (local.get $lut_p)  (i32.const 1056)))
            (local.set $kb     (i32.add (local.get $kb)     (i32.const 1)))
            (br $kb_loop)
          )
        )

        (local.set $row0 (i32.add (local.get $row0) (i32.const 16)))
        (br $strip_loop)
      )
    )
  )

  ;; --------------------------------------------------------------------------
  ;; 5. rmsnorm_f32(out: i32, x: i32, w: i32, n: i32, eps: f32)
  ;; --------------------------------------------------------------------------
  (func $rmsnorm_f32 (export "asmie_rmsnorm_f32_wasm")
    (param $out i32) (param $x i32) (param $w i32) (param $n i32) (param $eps f32)
    (local $i i32)
    (local $off i32)
    (local $acc v128)
    (local $xv v128)
    (local $v_inv v128)
    (local $ss f32)
    (local $ms f32)
    (local $inv_rms f32)
    (local $xf f32)

    (if (i32.eqz (local.get $n)) (then (return)))
    (local.set $acc (v128.const f32x4 0.0 0.0 0.0 0.0))

    ;; Pass 1: sum of squares
    (block $p1v_done
      (loop $p1v_loop
        (br_if $p1v_done (i32.gt_u (i32.add (local.get $i) (i32.const 4)) (local.get $n)))
        (local.set $xv (v128.load (i32.add (local.get $x) (i32.shl (local.get $i) (i32.const 2)))))
        (local.set $acc (f32x4.add (local.get $acc) (f32x4.mul (local.get $xv) (local.get $xv))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $p1v_loop)
      )
    )
    (local.set $ss (call $hsum_f32x4 (local.get $acc)))
    (block $p1t_done
      (loop $p1t_loop
        (br_if $p1t_done (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $xf (f32.load (i32.add (local.get $x) (i32.shl (local.get $i) (i32.const 2)))))
        (local.set $ss (f32.add (local.get $ss) (f32.mul (local.get $xf) (local.get $xf))))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $p1t_loop)
      )
    )

    (local.set $ms (f32.add (f32.div (local.get $ss) (f32.convert_i32_u (local.get $n))) (local.get $eps)))
    (if (f32.le (local.get $ms) (f32.const 0.0))
      (then (local.set $inv_rms (f32.const 0.0)))
      (else (local.set $inv_rms (f32.div (f32.const 1.0) (f32.sqrt (local.get $ms)))))
    )
    (local.set $v_inv (f32x4.splat (local.get $inv_rms)))

    ;; Pass 2: normalize and scale
    (local.set $i (i32.const 0))
    (if (local.get $w)
      (then
        (block $p2w_done
          (loop $p2w_loop
            (br_if $p2w_done (i32.gt_u (i32.add (local.get $i) (i32.const 4)) (local.get $n)))
            (local.set $off (i32.shl (local.get $i) (i32.const 2)))
            (v128.store (i32.add (local.get $out) (local.get $off))
              (f32x4.mul
                (f32x4.mul (v128.load (i32.add (local.get $x) (local.get $off))) (local.get $v_inv))
                (v128.load (i32.add (local.get $w) (local.get $off)))))
            (local.set $i (i32.add (local.get $i) (i32.const 4)))
            (br $p2w_loop)
          )
        )
        (block $p2wt_done
          (loop $p2wt_loop
            (br_if $p2wt_done (i32.ge_u (local.get $i) (local.get $n)))
            (local.set $off (i32.shl (local.get $i) (i32.const 2)))
            (f32.store (i32.add (local.get $out) (local.get $off))
              (f32.mul
                (f32.mul (f32.load (i32.add (local.get $x) (local.get $off))) (local.get $inv_rms))
                (f32.load (i32.add (local.get $w) (local.get $off)))))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $p2wt_loop)
          )
        )
      )
      (else
        (block $p2n_done
          (loop $p2n_loop
            (br_if $p2n_done (i32.gt_u (i32.add (local.get $i) (i32.const 4)) (local.get $n)))
            (local.set $off (i32.shl (local.get $i) (i32.const 2)))
            (v128.store (i32.add (local.get $out) (local.get $off))
              (f32x4.mul (v128.load (i32.add (local.get $x) (local.get $off))) (local.get $v_inv)))
            (local.set $i (i32.add (local.get $i) (i32.const 4)))
            (br $p2n_loop)
          )
        )
        (block $p2nt_done
          (loop $p2nt_loop
            (br_if $p2nt_done (i32.ge_u (local.get $i) (local.get $n)))
            (local.set $off (i32.shl (local.get $i) (i32.const 2)))
            (f32.store (i32.add (local.get $out) (local.get $off))
              (f32.mul (f32.load (i32.add (local.get $x) (local.get $off))) (local.get $inv_rms)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $p2nt_loop)
          )
        )
      )
    )
  )

  ;; --------------------------------------------------------------------------
  ;; 6. swiglu_f32(out: i32, gate: i32, up: i32, n: i32)
  ;;    out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
  ;; --------------------------------------------------------------------------
  (func $swiglu_f32 (export "asmie_swiglu_f32_wasm")
    (param $out i32) (param $gate i32) (param $up i32) (param $n i32)
    (local $i i32)
    (local $off i32)
    (local $gv v128)
    (local $uv v128)
    (local $ev v128)
    (local $siluv v128)
    (local $gf f32)
    (local $uf f32)
    (local $ef f32)
    (local $siluf f32)

    (block $sv_done
      (loop $sv_loop
        (br_if $sv_done (i32.gt_u (i32.add (local.get $i) (i32.const 4)) (local.get $n)))
        (local.set $off (i32.shl (local.get $i) (i32.const 2)))
        (local.set $gv (v128.load (i32.add (local.get $gate) (local.get $off))))
        (local.set $uv (v128.load (i32.add (local.get $up)   (local.get $off))))
        (local.set $ev (call $fast_expf_v128 (f32x4.neg (local.get $gv))))
        (local.set $siluv
          (v128.andnot
            (f32x4.div (local.get $gv) (f32x4.add (v128.const f32x4 1.0 1.0 1.0 1.0) (local.get $ev)))
            (f32x4.lt (local.get $gv) (v128.const f32x4 -88.0 -88.0 -88.0 -88.0))))
        (v128.store (i32.add (local.get $out) (local.get $off))
          (f32x4.mul (local.get $siluv) (local.get $uv)))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $sv_loop)
      )
    )

    (block $st_done
      (loop $st_loop
        (br_if $st_done (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $off (i32.shl (local.get $i) (i32.const 2)))
        (local.set $gf (f32.load (i32.add (local.get $gate) (local.get $off))))
        (local.set $uf (f32.load (i32.add (local.get $up)   (local.get $off))))
        (if (f32.lt (local.get $gf) (f32.const -88.0))
          (then (local.set $siluf (f32.const 0.0)))
          (else
            (local.set $ef (f32x4.extract_lane 0 (call $fast_expf_v128 (f32x4.splat (f32.neg (local.get $gf))))))
            (local.set $siluf (f32.div (local.get $gf) (f32.add (f32.const 1.0) (local.get $ef)))))
        )
        (f32.store (i32.add (local.get $out) (local.get $off))
          (f32.mul (local.get $siluf) (local.get $uf)))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $st_loop)
      )
    )
  )
)
