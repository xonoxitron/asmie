//! Safe `#![no_std]`-compatible RAII wrappers for ASMIE-NANO (<2 KB SRAM zero-float engine).
//!
//! Both `NanoModel<'a>` and `NanoContext<'m, 'b, 's>` require ZERO heap allocation:
//! they borrow immutable Flash/ROM weight blobs (`&[u8]`) and caller-provided static
//! SRAM buffers (`&mut [u8]`), and `NanoContext::drop` automatically calls
//! `asmie_nano_ctx_zeroize()` to scrub activations and KV cache on drop.

use core::ffi::CStr;
use core::fmt;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr;

use crate::ffi;

pub type NanoHeader = ffi::asmie_nano_hdr_t;

/// 4-byte aligned static SRAM buffer for zero-malloc `#![no_std]` `NanoContext` execution.
#[repr(C, align(4))]
pub struct AlignedSram<const N: usize>(pub [u8; N]);

impl<const N: usize> AlignedSram<N> {
    pub const fn zeroed() -> Self {
        Self([0u8; N])
    }

    pub const fn filled(byte: u8) -> Self {
        Self([byte; N])
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl<const N: usize> Default for AlignedSram<N> {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Error returned by ASMIE-NANO integer inference APIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NanoError {
    InvalidArg,
    Oom,
    Format,
    Unsupported,
    Corrupt,
    Bounds,
    Overflow,
    Unknown(i32),
}

impl NanoError {
    pub fn from_code(code: i32) -> Result<(), Self> {
        match code {
            0 => Ok(()),
            ffi::ASMIE_NANO_ERR_INVALID_ARG => Err(Self::InvalidArg),
            ffi::ASMIE_NANO_ERR_OOM => Err(Self::Oom),
            ffi::ASMIE_NANO_ERR_FORMAT => Err(Self::Format),
            ffi::ASMIE_NANO_ERR_UNSUPPORTED => Err(Self::Unsupported),
            ffi::ASMIE_NANO_ERR_CORRUPT => Err(Self::Corrupt),
            ffi::ASMIE_NANO_ERR_BOUNDS => Err(Self::Bounds),
            ffi::ASMIE_NANO_ERR_OVERFLOW => Err(Self::Overflow),
            other => Err(Self::Unknown(other)),
        }
    }
}

impl fmt::Display for NanoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArg => f.write_str("asmie_nano: invalid argument"),
            Self::Oom => f.write_str("asmie_nano: insufficient SRAM buffer"),
            Self::Format => f.write_str("asmie_nano: invalid ASMN container format"),
            Self::Unsupported => f.write_str("asmie_nano: unsupported configuration"),
            Self::Corrupt => f.write_str("asmie_nano: CRC32 / payload corruption"),
            Self::Bounds => f.write_str("asmie_nano: out-of-bounds token or buffer"),
            Self::Overflow => f.write_str("asmie_nano: integer overflow"),
            Self::Unknown(c) => write!(f, "asmie_nano: error code {c}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for NanoError {}

/// Compute exact static SRAM bytes required for `hdr`, or 0 if invalid.
pub fn sram_required(hdr: &NanoHeader) -> usize {
    unsafe { ffi::asmie_nano_sram_required(hdr as *const NanoHeader) as usize }
}

/// Deterministic greedy argmax over integer logits.
pub fn argmax(logits: &[i32]) -> u16 {
    if logits.is_empty() || logits.len() > u16::MAX as usize {
        return 0;
    }
    unsafe { ffi::asmie_nano_argmax(logits.as_ptr(), logits.len() as u16) }
}

/// Deterministic integer top-K sampler using a caller-owned xorshift32 seed state.
pub fn sample(logits: &[i32], top_k: u16, rng_state: &mut u32) -> u16 {
    if logits.is_empty() || logits.len() > u16::MAX as usize {
        return 0;
    }
    unsafe {
        ffi::asmie_nano_sample(
            logits.as_ptr(),
            logits.len() as u16,
            top_k,
            rng_state as *mut u32,
        )
    }
}

/// Query exact byte length required to synthesize a demo ASMN blob.
pub fn demo_blob_size(cfg: Option<&NanoHeader>) -> usize {
    let cfg_ptr = cfg.map_or(ptr::null(), |c| c as *const NanoHeader);
    unsafe { ffi::asmie_nano_build_demo_blob(ptr::null_mut(), 0, cfg_ptr, 0) as usize }
}

/// Synthesize a deterministic ASMN demo blob into a caller-supplied static buffer.
pub fn build_demo_blob(
    out: &mut [u8],
    cfg: Option<&NanoHeader>,
    seed: u32,
) -> Result<usize, NanoError> {
    if out.len() > u32::MAX as usize {
        return Err(NanoError::InvalidArg);
    }
    let cfg_ptr = cfg.map_or(ptr::null(), |c| c as *const NanoHeader);
    let written =
        unsafe { ffi::asmie_nano_build_demo_blob(out.as_mut_ptr(), out.len() as u32, cfg_ptr, seed) };
    if written == 0 {
        return Err(NanoError::Bounds);
    }
    Ok(written as usize)
}

/// Return active ASMIE-NANO integer GEMV backend identifier.
pub fn backend_name() -> &'static str {
    let p = unsafe { ffi::asmie_nano_backend_name() };
    if p.is_null() {
        return "unknown";
    }
    unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("unknown")
}

/// Zero-copy XIP Flash/RAM descriptor for an ASMN binary model.
pub struct NanoModel<'a> {
    raw: ffi::asmie_nano_model_t,
    _blob: PhantomData<&'a [u8]>,
}

// Immutable XIP weight descriptors may be shared concurrently across threads.
unsafe impl<'a> Send for NanoModel<'a> {}
unsafe impl<'a> Sync for NanoModel<'a> {}

impl<'a> NanoModel<'a> {
    /// Validate (magic, geometry, bounds, CRC32) and bind an immutable ASMN blob.
    pub fn from_bytes(blob: &'a [u8]) -> Result<Self, NanoError> {
        if blob.is_empty() || blob.len() > u32::MAX as usize {
            return Err(NanoError::InvalidArg);
        }
        let mut raw = MaybeUninit::<ffi::asmie_nano_model_t>::zeroed();
        let rc = unsafe {
            ffi::asmie_nano_model_init(raw.as_mut_ptr(), blob.as_ptr(), blob.len() as u32)
        };
        NanoError::from_code(rc)?;
        Ok(Self {
            raw: unsafe { raw.assume_init() },
            _blob: PhantomData,
        })
    }

    pub fn header(&self) -> &NanoHeader {
        &self.raw.hdr
    }

    pub fn sram_required(&self) -> usize {
        sram_required(&self.raw.hdr)
    }

    pub fn vocab_size(&self) -> usize {
        self.raw.hdr.vocab as usize
    }

    pub fn dim(&self) -> usize {
        self.raw.hdr.dim as usize
    }

    pub fn ctx_len(&self) -> usize {
        self.raw.hdr.ctx_len as usize
    }

    pub fn blob_bytes(&self) -> usize {
        self.raw.blob_bytes as usize
    }

    pub fn as_raw(&self) -> &ffi::asmie_nano_model_t {
        &self.raw
    }
}

/// Zero-malloc static-SRAM execution context for `NanoModel`.
///
/// Automatically scrubs the entire borrowed SRAM slice via `asmie_nano_ctx_zeroize()`
/// when dropped.
pub struct NanoContext<'m, 'b, 's> {
    raw: ffi::asmie_nano_ctx_t,
    _model: PhantomData<&'m NanoModel<'b>>,
    _sram: PhantomData<&'s mut [u8]>,
}

unsafe impl<'m, 'b, 's> Send for NanoContext<'m, 'b, 's> {}

impl<'m, 'b, 's> NanoContext<'m, 'b, 's> {
    /// Partition caller-provided static `sram` buffer and bind to `model`.
    pub fn new(model: &'m NanoModel<'b>, sram: &'s mut [u8]) -> Result<Self, NanoError> {
        if sram.is_empty() || sram.len() > u32::MAX as usize {
            return Err(NanoError::InvalidArg);
        }
        let mut raw = MaybeUninit::<ffi::asmie_nano_ctx_t>::zeroed();
        let rc = unsafe {
            ffi::asmie_nano_ctx_init(
                raw.as_mut_ptr(),
                model.as_raw() as *const ffi::asmie_nano_model_t,
                sram.as_mut_ptr(),
                sram.len() as u32,
            )
        };
        NanoError::from_code(rc)?;
        Ok(Self {
            raw: unsafe { raw.assume_init() },
            _model: PhantomData,
            _sram: PhantomData,
        })
    }

    /// Run one zero-float integer decode step, writing `vocab` logits into `logits_out`.
    pub fn forward(&mut self, token_id: u16, logits_out: &mut [i32]) -> Result<(), NanoError> {
        let vocab = unsafe { (*self.raw.model).hdr.vocab as usize };
        if logits_out.len() < vocab {
            return Err(NanoError::Bounds);
        }
        let rc = unsafe {
            ffi::asmie_nano_forward(&mut self.raw, token_id, logits_out.as_mut_ptr())
        };
        NanoError::from_code(rc)
    }

    /// Run one zero-float decode step using internal `scratch32` and return greedy argmax.
    pub fn forward_argmax(&mut self, token_id: u16) -> Result<u16, NanoError> {
        let rc = unsafe { ffi::asmie_nano_forward(&mut self.raw, token_id, ptr::null_mut()) };
        NanoError::from_code(rc)?;
        let vocab = unsafe { (*self.raw.model).hdr.vocab };
        Ok(unsafe { ffi::asmie_nano_argmax(self.raw.scratch32, vocab) })
    }

    /// Run one zero-float decode step and sample from top-K integer logits.
    pub fn forward_sample(
        &mut self,
        token_id: u16,
        top_k: u16,
        rng_state: &mut u32,
    ) -> Result<u16, NanoError> {
        let rc = unsafe { ffi::asmie_nano_forward(&mut self.raw, token_id, ptr::null_mut()) };
        NanoError::from_code(rc)?;
        let vocab = unsafe { (*self.raw.model).hdr.vocab };
        Ok(unsafe {
            ffi::asmie_nano_sample(self.raw.scratch32, vocab, top_k, rng_state as *mut u32)
        })
    }

    /// Reset sequence position, counters, and KV cache.
    pub fn reset(&mut self) {
        unsafe { ffi::asmie_nano_ctx_reset(&mut self.raw) };
    }

    /// Explicitly scrub all activation, KV cache, and scratch SRAM bytes.
    pub fn zeroize(&mut self) {
        unsafe { ffi::asmie_nano_ctx_zeroize(&mut self.raw) };
    }

    pub fn cur_pos(&self) -> u16 {
        self.raw.cur_pos
    }

    pub fn tokens_done(&self) -> u32 {
        self.raw.tokens_done
    }

    pub fn gemv_calls(&self) -> u32 {
        self.raw.gemv_calls
    }

    pub fn sram_bytes(&self) -> usize {
        self.raw.sram_bytes as usize
    }
}

impl Drop for NanoContext<'_, '_, '_> {
    fn drop(&mut self) {
        unsafe {
            ffi::asmie_nano_ctx_zeroize(&mut self.raw);
        }
    }
}

#[cfg(feature = "std")]
pub mod owned {
    //! Convenience heap-backed `std` helpers around `#![no_std]` `NanoModel` / `NanoContext`.

    use super::*;
    use std::boxed::Box;
    use std::vec;
    use std::vec::Vec;

    /// Synthesize a deterministic ASMN demo blob into a `Vec<u8>`.
    pub fn build_demo_blob_vec(
        cfg: Option<&NanoHeader>,
        seed: u32,
    ) -> Result<Vec<u8>, NanoError> {
        let sz = demo_blob_size(cfg);
        if sz == 0 {
            return Err(NanoError::InvalidArg);
        }
        let mut buf = vec![0u8; sz];
        let written = build_demo_blob(&mut buf, cfg, seed)?;
        buf.truncate(written);
        Ok(buf)
    }

    /// Heap-owned ASMN model keeping its backing weight blob pinned in memory.
    pub struct OwnedNanoModel {
        _blob: Box<[u8]>,
        raw: Box<ffi::asmie_nano_model_t>,
    }

    unsafe impl Send for OwnedNanoModel {}
    unsafe impl Sync for OwnedNanoModel {}

    impl OwnedNanoModel {
        pub fn from_vec(blob: Vec<u8>) -> Result<Self, NanoError> {
            if blob.is_empty() || blob.len() > u32::MAX as usize {
                return Err(NanoError::InvalidArg);
            }
            let boxed_blob = blob.into_boxed_slice();
            let mut raw = Box::new(MaybeUninit::<ffi::asmie_nano_model_t>::zeroed());
            let rc = unsafe {
                ffi::asmie_nano_model_init(
                    raw.as_mut_ptr(),
                    boxed_blob.as_ptr(),
                    boxed_blob.len() as u32,
                )
            };
            NanoError::from_code(rc)?;
            let raw_init = unsafe { Box::from_raw(Box::into_raw(raw) as *mut ffi::asmie_nano_model_t) };
            Ok(Self {
                _blob: boxed_blob,
                raw: raw_init,
            })
        }

        pub fn demo(cfg: Option<&NanoHeader>, seed: u32) -> Result<Self, NanoError> {
            Self::from_vec(build_demo_blob_vec(cfg, seed)?)
        }

        pub fn header(&self) -> &NanoHeader {
            &self.raw.hdr
        }

        pub fn sram_required(&self) -> usize {
            sram_required(&self.raw.hdr)
        }

        pub fn blob_bytes(&self) -> usize {
            self.raw.blob_bytes as usize
        }

        pub fn as_raw(&self) -> &ffi::asmie_nano_model_t {
            &self.raw
        }
    }

    /// Heap-owned SRAM execution context borrowing an `OwnedNanoModel`,
    /// auto-zeroized on `Drop`.
    pub struct OwnedNanoContext<'m> {
        raw: ffi::asmie_nano_ctx_t,
        _sram: Box<[u32]>,
        _model: PhantomData<&'m OwnedNanoModel>,
    }

    unsafe impl<'m> Send for OwnedNanoContext<'m> {}

    impl<'m> OwnedNanoContext<'m> {
        pub fn new(model: &'m OwnedNanoModel) -> Result<Self, NanoError> {
            let need = model.sram_required();
            if need == 0 || need > u32::MAX as usize {
                return Err(NanoError::InvalidArg);
            }
            let words = need.div_ceil(4);
            let mut sram = vec![0u32; words].into_boxed_slice();
            let mut raw = MaybeUninit::<ffi::asmie_nano_ctx_t>::zeroed();
            let rc = unsafe {
                ffi::asmie_nano_ctx_init(
                    raw.as_mut_ptr(),
                    model.as_raw() as *const ffi::asmie_nano_model_t,
                    sram.as_mut_ptr() as *mut u8,
                    need as u32,
                )
            };
            NanoError::from_code(rc)?;
            Ok(Self {
                raw: unsafe { raw.assume_init() },
                _sram: sram,
                _model: PhantomData,
            })
        }

        pub fn forward(&mut self, token_id: u16) -> Result<Vec<i32>, NanoError> {
            let vocab = unsafe { (*self.raw.model).hdr.vocab as usize };
            let mut logits = vec![0i32; vocab];
            let rc = unsafe {
                ffi::asmie_nano_forward(&mut self.raw, token_id, logits.as_mut_ptr())
            };
            NanoError::from_code(rc)?;
            Ok(logits)
        }

        pub fn forward_argmax(&mut self, token_id: u16) -> Result<u16, NanoError> {
            let rc = unsafe { ffi::asmie_nano_forward(&mut self.raw, token_id, ptr::null_mut()) };
            NanoError::from_code(rc)?;
            let vocab = unsafe { (*self.raw.model).hdr.vocab };
            Ok(unsafe { ffi::asmie_nano_argmax(self.raw.scratch32, vocab) })
        }

        pub fn reset(&mut self) {
            unsafe { ffi::asmie_nano_ctx_reset(&mut self.raw) };
        }

        pub fn zeroize(&mut self) {
            unsafe { ffi::asmie_nano_ctx_zeroize(&mut self.raw) };
        }

        pub fn tokens_done(&self) -> u32 {
            self.raw.tokens_done
        }

        pub fn gemv_calls(&self) -> u32 {
            self.raw.gemv_calls
        }

        pub fn sram_bytes(&self) -> usize {
            self.raw.sram_bytes as usize
        }
    }

    impl Drop for OwnedNanoContext<'_> {
        fn drop(&mut self) {
            unsafe {
                ffi::asmie_nano_ctx_zeroize(&mut self.raw);
            }
        }
    }
}
