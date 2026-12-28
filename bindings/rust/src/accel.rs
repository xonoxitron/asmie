//! Safe `#![no_std]`-compatible and `std` RAII wrappers for ASMIE v0.5.0
//! Acceleration APIs (`include/asmie/asmie_accel.h`, `ASMIE_0.5`):
//! - O(1) 151K-vocab Tokenizer Index (`TokIndex`)
//! - Precomputed 151K-vocab Bitset Grammar Cache (`GrammarCache`)
//! - Native Token-ID Radix Prefix Cache (`RadixCache`)
//! - Adaptive Mixed-Bit TurboQuant KV + QJL (`turboquant_*_nbits`, `AdaptiveKvConfig`)
//! - Online Weight Repacking (`repack_*`, `gemv_repacked`)
//! - Advanced Samplers (`SamplerExt`, `sampler_apply_ext`)
//! - Self-Speculative SAM & Tree Verification (`SpecTreeConfig`)

use core::ffi::{c_void, CStr};

use crate::ffi;

pub type RadixConfig = ffi::asmie_radix_cfg_t;
pub type RadixStats = ffi::asmie_radix_stats_t;
pub type SpecTreeConfig = ffi::asmie_spec_tree_cfg_t;
pub type AdaptiveKvConfig = ffi::asmie_adaptive_kv_cfg_t;
pub type SamplerExt = ffi::asmie_sampler_ext_t;

/// Return active v0.5.0 acceleration backend label (e.g. `"x86_64-avx2-v5"`).
pub fn accel_backend_name() -> &'static str {
    let p = unsafe { ffi::asmie_accel_backend_name() };
    if p.is_null() {
        return "unknown";
    }
    unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("unknown")
}

pub fn radix_cfg_default() -> RadixConfig {
    unsafe { ffi::asmie_radix_cfg_default() }
}

pub fn spec_tree_cfg_default() -> SpecTreeConfig {
    unsafe { ffi::asmie_spec_tree_cfg_default() }
}

pub fn adaptive_kv_cfg_default() -> AdaptiveKvConfig {
    unsafe { ffi::asmie_adaptive_kv_cfg_default() }
}

pub fn sampler_ext_default() -> SamplerExt {
    unsafe { ffi::asmie_sampler_ext_default() }
}

pub fn turboquant_packed_bytes_nbits(d: u32, bits: u32, flags: u32) -> usize {
    unsafe { ffi::asmie_turboquant_packed_bytes_nbits(d, bits, flags) as usize }
}

pub fn turboquant_pack_nbits_into(
    dst: &mut [u8],
    src_rotated: &[f32],
    bits: u32,
    flags: u32,
) -> Result<usize, ffi::asmie_status_t> {
    if src_rotated.is_empty() || src_rotated.len() > u32::MAX as usize {
        return Err(ffi::ASMIE_ERR_INVALID_ARG);
    }
    let d = src_rotated.len() as u32;
    let need = turboquant_packed_bytes_nbits(d, bits, flags);
    if need == 0 || dst.len() < need {
        return Err(ffi::ASMIE_ERR_BOUNDS);
    }
    let st = unsafe {
        ffi::asmie_turboquant_pack_nbits(dst.as_mut_ptr(), src_rotated.as_ptr(), d, bits, flags)
    };
    if st == ffi::ASMIE_OK {
        Ok(need)
    } else {
        Err(st)
    }
}

pub fn turboquant_dot_nbits(
    q_rotated: &[f32],
    k_packed: &[u8],
    bits: u32,
    flags: u32,
) -> Result<f32, ffi::asmie_status_t> {
    if q_rotated.is_empty() || q_rotated.len() > u32::MAX as usize {
        return Err(ffi::ASMIE_ERR_INVALID_ARG);
    }
    let d = q_rotated.len() as u32;
    let need = turboquant_packed_bytes_nbits(d, bits, flags);
    if need == 0 || k_packed.len() < need {
        return Err(ffi::ASMIE_ERR_BOUNDS);
    }
    let mut out = 0.0f32;
    let st = unsafe {
        ffi::asmie_turboquant_dot_nbits(
            &mut out,
            q_rotated.as_ptr(),
            k_packed.as_ptr(),
            d,
            bits,
            flags,
        )
    };
    if st == ffi::ASMIE_OK {
        Ok(out)
    } else {
        Err(st)
    }
}

pub fn turboquant_unpack_nbits_into(
    dst_rotated: &mut [f32],
    src_packed: &[u8],
    bits: u32,
    flags: u32,
) -> Result<(), ffi::asmie_status_t> {
    if dst_rotated.is_empty() || dst_rotated.len() > u32::MAX as usize {
        return Err(ffi::ASMIE_ERR_INVALID_ARG);
    }
    let d = dst_rotated.len() as u32;
    let need = turboquant_packed_bytes_nbits(d, bits, flags);
    if need == 0 || src_packed.len() < need {
        return Err(ffi::ASMIE_ERR_BOUNDS);
    }
    let st = unsafe {
        ffi::asmie_turboquant_unpack_nbits(dst_rotated.as_mut_ptr(), src_packed.as_ptr(), d, bits, flags)
    };
    if st == ffi::ASMIE_OK {
        Ok(())
    } else {
        Err(st)
    }
}

pub fn repack_bytes_required(
    src_dtype: ffi::asmie_dtype_t,
    m: usize,
    k: usize,
    layout: ffi::asmie_repack_layout_t,
) -> usize {
    unsafe { ffi::asmie_repack_bytes_required(src_dtype, m, k, layout) }
}

pub fn repack_weights_into(
    dst: &mut [u8],
    src: &[u8],
    src_dtype: ffi::asmie_dtype_t,
    m: usize,
    k: usize,
    layout: ffi::asmie_repack_layout_t,
) -> Result<usize, ffi::asmie_status_t> {
    let need = repack_bytes_required(src_dtype, m, k, layout);
    if need == 0 {
        return Err(ffi::ASMIE_ERR_UNSUPPORTED);
    }
    if dst.len() < need {
        return Err(ffi::ASMIE_ERR_BOUNDS);
    }
    let st = unsafe {
        ffi::asmie_repack_weights(
            dst.as_mut_ptr() as *mut c_void,
            dst.len(),
            src.as_ptr() as *const c_void,
            src_dtype,
            m,
            k,
            layout,
        )
    };
    if st == ffi::ASMIE_OK {
        Ok(need)
    } else {
        Err(st)
    }
}

pub fn sampler_apply_ext(
    logits: &mut [f32],
    recent_tokens: &[i32],
    ext: &mut SamplerExt,
    rng_state: &mut u64,
) -> Result<(), ffi::asmie_status_t> {
    if logits.is_empty() || logits.len() > u32::MAX as usize || recent_tokens.len() > u32::MAX as usize {
        return Err(ffi::ASMIE_ERR_INVALID_ARG);
    }
    let rec_ptr = if recent_tokens.is_empty() {
        core::ptr::null()
    } else {
        recent_tokens.as_ptr()
    };
    let st = unsafe {
        ffi::asmie_sampler_apply_ext(
            logits.as_mut_ptr(),
            logits.len() as u32,
            rec_ptr,
            recent_tokens.len() as u32,
            ext,
            rng_state,
        )
    };
    if st == ffi::ASMIE_OK {
        Ok(())
    } else {
        Err(st)
    }
}

#[cfg(feature = "std")]
pub mod hosted {
    use core::ffi::c_char;
    use core::ptr::{self, NonNull};
    use std::ffi::CString;
    use std::path::Path;
    use std::string::String;
    use std::vec;
    use std::vec::Vec;

    use crate::accel::{
        repack_bytes_required, repack_weights_into, turboquant_pack_nbits_into,
        turboquant_packed_bytes_nbits, turboquant_unpack_nbits_into, RadixConfig, RadixStats,
    };
    use crate::ffi;
    use crate::{check_status, Context, Error, Model, Status};

    pub fn turboquant_pack_nbits(
        src_rotated: &[f32],
        bits: u32,
        flags: u32,
    ) -> Result<Vec<u8>, Error> {
        if src_rotated.is_empty() || src_rotated.len() > u32::MAX as usize {
            return Err(Error::new("turboquant_pack_nbits", Status::InvalidArg));
        }
        let need = turboquant_packed_bytes_nbits(src_rotated.len() as u32, bits, flags);
        if need == 0 {
            return Err(Error::new("turboquant_pack_nbits", Status::InvalidArg));
        }
        let mut dst = vec![0u8; need];
        turboquant_pack_nbits_into(&mut dst, src_rotated, bits, flags)
            .map_err(|st| Error::new("asmie_turboquant_pack_nbits", Status::from_raw(st)))?;
        Ok(dst)
    }

    pub fn turboquant_unpack_nbits(
        src_packed: &[u8],
        d: usize,
        bits: u32,
        flags: u32,
    ) -> Result<Vec<f32>, Error> {
        let mut dst = vec![0.0f32; d];
        turboquant_unpack_nbits_into(&mut dst, src_packed, bits, flags)
            .map_err(|st| Error::new("asmie_turboquant_unpack_nbits", Status::from_raw(st)))?;
        Ok(dst)
    }

    pub fn repack_weights(
        src: &[u8],
        src_dtype: ffi::asmie_dtype_t,
        m: usize,
        k: usize,
        layout: ffi::asmie_repack_layout_t,
    ) -> Result<Vec<u8>, Error> {
        let need = repack_bytes_required(src_dtype, m, k, layout);
        if need == 0 {
            return Err(Error::new("repack_weights", Status::Unsupported));
        }
        let mut dst = vec![0u8; need];
        repack_weights_into(&mut dst, src, src_dtype, m, k, layout)
            .map_err(|st| Error::new("asmie_repack_weights", Status::from_raw(st)))?;
        Ok(dst)
    }

    /// RAII handle to an immutable O(1) hash/trie tokenizer index.
    pub struct TokIndex<'m> {
        raw: NonNull<ffi::asmie_tok_index_t>,
        _model: &'m Model,
    }

    unsafe impl Send for TokIndex<'_> {}
    unsafe impl Sync for TokIndex<'_> {}

    impl<'m> TokIndex<'m> {
        pub fn new(model: &'m Model) -> Result<Self, Error> {
            let mut ptr_out: *mut ffi::asmie_tok_index_t = ptr::null_mut();
            check_status(
                unsafe { ffi::asmie_tok_index_create(&mut ptr_out, model.tokenizer_raw()) },
                "asmie_tok_index_create",
            )?;
            let raw = NonNull::new(ptr_out)
                .ok_or_else(|| Error::new("asmie_tok_index_create", Status::Internal))?;
            Ok(Self { raw, _model: model })
        }

        pub fn tokenize(&self, text: &str, add_bos: bool) -> Result<Vec<i32>, Error> {
            let mut cap = text.len().saturating_add(16).max(64);
            let ptr = if text.is_empty() {
                c"".as_ptr()
            } else {
                text.as_ptr() as *const c_char
            };
            for _ in 0..4 {
                let mut ids = vec![0i32; cap];
                let mut count: usize = 0;
                let st = unsafe {
                    ffi::asmie_tokenize_indexed(
                        self.raw.as_ptr(),
                        ptr,
                        text.len(),
                        ids.as_mut_ptr(),
                        ids.len(),
                        &mut count,
                        add_bos,
                    )
                };
                if st == ffi::ASMIE_OK {
                    ids.truncate(count);
                    return Ok(ids);
                }
                if st != ffi::ASMIE_ERR_BOUNDS && st != ffi::ASMIE_ERR_OOM {
                    check_status(st, "asmie_tokenize_indexed")?;
                }
                cap = count.max(cap.saturating_mul(2)).saturating_add(32);
            }
            Err(Error::new("asmie_tokenize_indexed", Status::Bounds))
        }

        pub fn detokenize_batch(&self, ids: &[i32]) -> Result<String, Error> {
            if ids.is_empty() {
                return Ok(String::new());
            }
            let mut cap = ids.len().saturating_mul(16).max(256);
            for _ in 0..4 {
                let mut buf = vec![0u8; cap];
                let mut out_len: usize = 0;
                let st = unsafe {
                    ffi::asmie_detokenize_batch(
                        self.raw.as_ptr(),
                        ids.as_ptr(),
                        ids.len(),
                        buf.as_mut_ptr() as *mut c_char,
                        buf.len(),
                        &mut out_len,
                    )
                };
                if st == ffi::ASMIE_OK {
                    return Ok(String::from_utf8_lossy(&buf[..out_len]).into_owned());
                }
                if st != ffi::ASMIE_ERR_BOUNDS {
                    check_status(st, "asmie_detokenize_batch")?;
                }
                cap = out_len.max(cap.saturating_mul(2)).saturating_add(64);
            }
            Err(Error::new("asmie_detokenize_batch", Status::Bounds))
        }

        pub(crate) fn as_raw(&self) -> *const ffi::asmie_tok_index_t {
            self.raw.as_ptr() as *const ffi::asmie_tok_index_t
        }
    }

    impl Drop for TokIndex<'_> {
        fn drop(&mut self) {
            unsafe { ffi::asmie_tok_index_destroy(self.raw.as_ptr()) };
        }
    }

    /// RAII handle to an immutable precomputed bitset grammar cache.
    pub struct GrammarCache<'m> {
        raw: NonNull<ffi::asmie_grammar_cache_t>,
        _model: &'m Model,
    }

    unsafe impl Send for GrammarCache<'_> {}
    unsafe impl Sync for GrammarCache<'_> {}

    impl<'m> GrammarCache<'m> {
        pub fn json(model: &'m Model) -> Result<Self, Error> {
            let mut ptr_out: *mut ffi::asmie_grammar_cache_t = ptr::null_mut();
            check_status(
                unsafe {
                    ffi::asmie_grammar_cache_create(
                        &mut ptr_out,
                        model.tokenizer_raw(),
                        ffi::ASMIE_GRAMMAR_JSON,
                        ptr::null(),
                        0,
                    )
                },
                "asmie_grammar_cache_create",
            )?;
            let raw = NonNull::new(ptr_out)
                .ok_or_else(|| Error::new("asmie_grammar_cache_create", Status::Internal))?;
            Ok(Self { raw, _model: model })
        }

        pub fn from_spec(
            model: &'m Model,
            kind: ffi::asmie_grammar_v5_kind_t,
            spec: &str,
        ) -> Result<Self, Error> {
            let mut ptr_out: *mut ffi::asmie_grammar_cache_t = ptr::null_mut();
            check_status(
                unsafe {
                    ffi::asmie_grammar_cache_create_spec(
                        &mut ptr_out,
                        model.tokenizer_raw(),
                        kind,
                        spec.as_ptr() as *const c_char,
                        spec.len(),
                    )
                },
                "asmie_grammar_cache_create_spec",
            )?;
            let raw = NonNull::new(ptr_out)
                .ok_or_else(|| Error::new("asmie_grammar_cache_create_spec", Status::Internal))?;
            Ok(Self { raw, _model: model })
        }

        pub fn save_file<P: AsRef<Path>>(&self, path: P) -> Result<(), Error> {
            let s = path
                .as_ref()
                .to_str()
                .ok_or_else(|| Error::new("GrammarCache::save_file", Status::InvalidArg))?;
            let cs = CString::new(s)
                .map_err(|_| Error::new("GrammarCache::save_file", Status::InvalidArg))?;
            check_status(
                unsafe { ffi::asmie_grammar_cache_save_file(self.raw.as_ptr(), cs.as_ptr()) },
                "asmie_grammar_cache_save_file",
            )
        }

        pub(crate) fn as_raw(&self) -> *const ffi::asmie_grammar_cache_t {
            self.raw.as_ptr() as *const ffi::asmie_grammar_cache_t
        }
    }

    impl Drop for GrammarCache<'_> {
        fn drop(&mut self) {
            unsafe { ffi::asmie_grammar_cache_destroy(self.raw.as_ptr()) };
        }
    }

    /// RAII handle to a native C Token-ID Radix Prefix Cache.
    pub struct RadixCache {
        raw: NonNull<ffi::asmie_radix_cache_t>,
    }

    unsafe impl Send for RadixCache {}

    impl RadixCache {
        pub fn new(cfg: Option<&RadixConfig>) -> Result<Self, Error> {
            let mut ptr_out: *mut ffi::asmie_radix_cache_t = ptr::null_mut();
            let c_ptr = cfg.map_or(ptr::null(), |c| c as *const RadixConfig);
            check_status(
                unsafe { ffi::asmie_radix_cache_create(&mut ptr_out, c_ptr) },
                "asmie_radix_cache_create",
            )?;
            let raw = NonNull::new(ptr_out)
                .ok_or_else(|| Error::new("asmie_radix_cache_create", Status::Internal))?;
            Ok(Self { raw })
        }

        pub fn clear(&mut self) {
            unsafe { ffi::asmie_radix_cache_clear(self.raw.as_ptr()) };
        }

        pub fn insert(&mut self, ctx: &Context<'_>, tokens: &[i32]) -> Result<(), Error> {
            check_status(
                unsafe {
                    ffi::asmie_radix_cache_insert(
                        self.raw.as_ptr(),
                        ctx.as_raw(),
                        tokens.as_ptr(),
                        tokens.len(),
                    )
                },
                "asmie_radix_cache_insert",
            )
        }

        pub fn longest_match(&self, tokens: &[i32]) -> (usize, u64) {
            let mut mid: u64 = 0;
            let n = unsafe {
                ffi::asmie_radix_cache_longest_match(
                    self.raw.as_ptr(),
                    tokens.as_ptr(),
                    tokens.len(),
                    &mut mid,
                )
            };
            (n, mid)
        }

        pub fn restore(&mut self, ctx: &mut Context<'_>, tokens: &[i32]) -> Result<usize, Error> {
            let mut matched: usize = 0;
            check_status(
                unsafe {
                    ffi::asmie_radix_cache_restore(
                        self.raw.as_ptr(),
                        ctx.as_raw_mut(),
                        tokens.as_ptr(),
                        tokens.len(),
                        &mut matched,
                    )
                },
                "asmie_radix_cache_restore",
            )?;
            Ok(matched)
        }

        pub fn stats(&self) -> Result<RadixStats, Error> {
            let mut st = RadixStats::default();
            check_status(
                unsafe { ffi::asmie_radix_cache_stats(self.raw.as_ptr(), &mut st) },
                "asmie_radix_cache_stats",
            )?;
            Ok(st)
        }
    }

    impl Drop for RadixCache {
        fn drop(&mut self) {
            unsafe { ffi::asmie_radix_cache_destroy(self.raw.as_ptr()) };
        }
    }
}
