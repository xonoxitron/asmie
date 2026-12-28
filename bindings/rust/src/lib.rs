//! ASMIE - Assembly Inference Engine (v0.5.0)
//!
//! Zero-crate-dependency safe RAII Rust bindings linking directly against `libasmie`:
//! - `#![no_std]`-compatible `ffi`, `nano` (`NanoModel`, `NanoContext`), and `frontier`
//!   modules (FWHT, `TurboQuant` 3-bit KV, OCP MXFP4, Gated `DeltaNet`, Audio Mel, Vision Patch)
//! - Hosted `std` RAII wrappers (`Model`, `Context`, `Grammar`, `Lora`, prefix snapshots,
//!   N-gram speculative decoding, embeddings, profiler, SHA-256 verification, sandbox
//!   confinement, and automatic `Drop` zeroization)

#![cfg_attr(not(feature = "std"), no_std)]

pub mod accel;
pub mod ffi;
pub mod frontier;
pub mod nano;

pub use accel::{
    accel_backend_name, adaptive_kv_cfg_default, radix_cfg_default, repack_bytes_required,
    repack_weights_into, sampler_apply_ext, sampler_ext_default, spec_tree_cfg_default,
    turboquant_dot_nbits, turboquant_pack_nbits_into, turboquant_packed_bytes_nbits,
    turboquant_unpack_nbits_into, AdaptiveKvConfig, RadixConfig, RadixStats, SamplerExt,
    SpecTreeConfig,
};
#[cfg(feature = "std")]
pub use accel::hosted::{
    repack_weights, turboquant_pack_nbits, turboquant_unpack_nbits, GrammarCache, RadixCache,
    TokIndex,
};

pub use frontier::{
    audio_mel_frames, audio_mel_spectrogram_into, audio_mel_spectrogram_pcm16_into,
    deltanet_step_f32_into, dequantize_row_mxfp4_into, frontier_backend_name, fwht_f32,
    gemv_mxfp4_f32_into, linear_project_f32_into, quantize_row_mxfp4_into, turboquant_dot_3bit,
    turboquant_pack_3bit_into, turboquant_packed_bytes, turboquant_unpack_3bit_into,
    vec_dot_mxfp4_f32, vision_patch_embed_into, MelConfig, SpecStats, VisionConfig,
};
pub use nano::{AlignedSram, NanoContext, NanoError, NanoHeader, NanoModel};
#[cfg(feature = "std")]
pub use frontier::hosted::{
    audio_mel_spectrogram, audio_mel_spectrogram_pcm16, deltanet_step_f32, dequantize_row_mxfp4,
    gemv_mxfp4_f32, linear_project_f32, quantize_row_mxfp4, turboquant_pack_3bit,
    turboquant_unpack_3bit, vision_patch_embed, Lora, LoraLayerMatrices,
};
#[cfg(feature = "std")]
pub use nano::owned::{OwnedNanoContext, OwnedNanoModel};

#[cfg(feature = "std")]
mod hosted {
    use core::ffi::{c_char, c_int, c_void, CStr};
    use core::marker::PhantomData;
    use core::mem::MaybeUninit;
    use core::ptr::{self, NonNull};
    use std::any::Any;
    use std::boxed::Box;
    use std::ffi::CString;
    use std::fmt;
    use std::panic::{self, AssertUnwindSafe};
    use std::path::Path;
    use std::string::String;
    use std::vec;
    use std::vec::Vec;

    use crate::ffi;

    // ========================================================================
    // 1. Error & Enums
    // ========================================================================

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(i32)]
    pub enum Status {
        Ok = ffi::ASMIE_OK,
        InvalidArg = ffi::ASMIE_ERR_INVALID_ARG,
        Oom = ffi::ASMIE_ERR_OOM,
        Io = ffi::ASMIE_ERR_IO,
        Format = ffi::ASMIE_ERR_FORMAT,
        Unsupported = ffi::ASMIE_ERR_UNSUPPORTED,
        Corrupt = ffi::ASMIE_ERR_CORRUPT,
        Align = ffi::ASMIE_ERR_ALIGN,
        Bounds = ffi::ASMIE_ERR_BOUNDS,
        NotFound = ffi::ASMIE_ERR_NOT_FOUND,
        State = ffi::ASMIE_ERR_STATE,
        Overflow = ffi::ASMIE_ERR_OVERFLOW,
        Internal = ffi::ASMIE_ERR_INTERNAL,
    }

    impl Status {
        pub fn from_raw(code: ffi::asmie_status_t) -> Self {
            match code {
                ffi::ASMIE_OK => Self::Ok,
                ffi::ASMIE_ERR_INVALID_ARG => Self::InvalidArg,
                ffi::ASMIE_ERR_OOM => Self::Oom,
                ffi::ASMIE_ERR_IO => Self::Io,
                ffi::ASMIE_ERR_FORMAT => Self::Format,
                ffi::ASMIE_ERR_UNSUPPORTED => Self::Unsupported,
                ffi::ASMIE_ERR_CORRUPT => Self::Corrupt,
                ffi::ASMIE_ERR_ALIGN => Self::Align,
                ffi::ASMIE_ERR_BOUNDS => Self::Bounds,
                ffi::ASMIE_ERR_NOT_FOUND => Self::NotFound,
                ffi::ASMIE_ERR_STATE => Self::State,
                ffi::ASMIE_ERR_OVERFLOW => Self::Overflow,
                _ => Self::Internal,
            }
        }

        pub fn description(self) -> &'static str {
            let p = unsafe { ffi::asmie_status_str(self as i32) };
            if p.is_null() {
                return "unknown error";
            }
            unsafe { CStr::from_ptr(p) }
                .to_str()
                .unwrap_or("unknown error")
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Error {
        pub op: &'static str,
        pub status: Status,
    }

    impl Error {
        pub fn new(op: &'static str, status: Status) -> Self {
            Self { op, status }
        }
    }

    impl fmt::Display for Error {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "asmie: {} failed: {} ({})",
                self.op,
                self.status.description(),
                self.status as i32
            )
        }
    }

    impl std::error::Error for Error {}

    pub fn check_status(st: ffi::asmie_status_t, op: &'static str) -> Result<(), Error> {
        if st == ffi::ASMIE_OK {
            Ok(())
        } else {
            Err(Error::new(op, Status::from_raw(st)))
        }
    }

    pub type CpuInfo = ffi::asmie_cpu_info_t;
    pub type MemoryBudget = ffi::asmie_memory_budget_t;
    pub type ModelConfig = ffi::asmie_model_config_t;
    pub type PerfStats = ffi::asmie_perf_stats_t;
    pub type OpProfileEntry = ffi::asmie_op_profile_entry_t;
    pub type OpProfile = ffi::asmie_op_profile_t;
    pub type SandboxStatus = ffi::asmie_sandbox_status_t;

    // ========================================================================
    // 2. Platform, ISA, Crypto & Sandbox Helpers
    // ========================================================================

    pub fn version() -> &'static str {
        ffi::ASMIE_VERSION_STRING
    }

    pub fn detect_isa() -> u64 {
        unsafe { ffi::asmie_cpu_detect_isa() }
    }

    pub fn check_isa(requested_isa: u64) -> Result<(), (u64, Error)> {
        let mut missing: u64 = 0;
        let st = unsafe { ffi::asmie_cpu_check_isa(requested_isa, &mut missing) };
        if st == ffi::ASMIE_OK {
            Ok(())
        } else {
            Err((missing, Error::new("asmie_cpu_check_isa", Status::from_raw(st))))
        }
    }

    pub fn cpu_info() -> CpuInfo {
        let mut info = MaybeUninit::<CpuInfo>::zeroed();
        unsafe {
            ffi::asmie_cpu_get_info(info.as_mut_ptr());
            info.assume_init()
        }
    }

    pub fn isa_name(isa_bit: u64) -> &'static str {
        let p = unsafe { ffi::asmie_isa_name(isa_bit) };
        if p.is_null() {
            return "unknown";
        }
        unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("unknown")
    }

    pub fn dtype_name(dtype: ffi::asmie_dtype_t) -> &'static str {
        let p = unsafe { ffi::asmie_dtype_name(dtype) };
        if p.is_null() {
            return "unknown";
        }
        unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("unknown")
    }

    pub fn format_name(fmt: ffi::asmie_format_t) -> &'static str {
        let p = unsafe { ffi::asmie_format_name(fmt) };
        if p.is_null() {
            return "unknown";
        }
        unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("unknown")
    }

    pub fn secure_zero(buf: &mut [u8]) {
        if !buf.is_empty() {
            unsafe { ffi::asmie_secure_zero(buf.as_mut_ptr() as *mut c_void, buf.len()) };
        }
    }

    pub fn ct_memeq(a: &[u8], b: &[u8]) -> bool {
        if a.len() != b.len() {
            return false;
        }
        if a.is_empty() {
            return true;
        }
        unsafe {
            ffi::asmie_ct_memeq(
                a.as_ptr() as *const c_void,
                b.as_ptr() as *const c_void,
                a.len(),
            )
        }
    }

    pub fn sha256(data: &[u8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        let ptr = if data.is_empty() {
            ptr::null()
        } else {
            data.as_ptr() as *const c_void
        };
        unsafe { ffi::asmie_sha256(ptr, data.len(), out.as_mut_ptr()) };
        out
    }

    pub fn sha256_to_hex(digest: &[u8; 32]) -> String {
        let mut hex = [0 as c_char; 65];
        unsafe { ffi::asmie_sha256_hex(digest.as_ptr(), hex.as_mut_ptr()) };
        unsafe { CStr::from_ptr(hex.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    pub fn sha256_hex(data: &[u8]) -> String {
        sha256_to_hex(&sha256(data))
    }

    pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        let kp = if key.is_empty() {
            ptr::null()
        } else {
            key.as_ptr() as *const c_void
        };
        let dp = if data.is_empty() {
            ptr::null()
        } else {
            data.as_ptr() as *const c_void
        };
        unsafe { ffi::asmie_hmac_sha256(kp, key.len(), dp, data.len(), out.as_mut_ptr()) };
        out
    }

    pub fn parse_sha256_hex(hex_str: &str) -> Result<[u8; 32], Error> {
        let bytes = hex_str.as_bytes();
        if bytes.len() != 64 {
            return Err(Error::new("parse_sha256_hex", Status::InvalidArg));
        }
        let nibble = |b: u8| -> Result<u8, Error> {
            match b {
                b'0'..=b'9' => Ok(b - b'0'),
                b'a'..=b'f' => Ok(b - b'a' + 10),
                b'A'..=b'F' => Ok(b - b'A' + 10),
                _ => Err(Error::new("parse_sha256_hex", Status::InvalidArg)),
            }
        };
        let mut out = [0u8; 32];
        for i in 0..32 {
            out[i] = (nibble(bytes[2 * i])? << 4) | nibble(bytes[2 * i + 1])?;
        }
        Ok(out)
    }

    #[derive(Clone, Debug, Default)]
    pub struct SandboxConfig {
        pub flags: u32,
        pub rlimit_cpu_secs: u32,
        pub rlimit_as_bytes: u64,
        pub readonly_path: Option<String>,
    }

    pub fn sandbox_lock(cfg: &SandboxConfig) -> Result<SandboxStatus, Error> {
        let c_path = match &cfg.readonly_path {
            Some(p) => Some(
                CString::new(p.as_str())
                    .map_err(|_| Error::new("sandbox_lock", Status::InvalidArg))?,
            ),
            None => None,
        };
        let raw_cfg = ffi::asmie_sandbox_cfg_t {
            flags: cfg.flags,
            rlimit_cpu_secs: cfg.rlimit_cpu_secs,
            rlimit_as_bytes: cfg.rlimit_as_bytes,
            readonly_path: c_path.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
        };
        let mut status = SandboxStatus::default();
        check_status(
            unsafe { ffi::asmie_sandbox_lock(&raw_cfg, &mut status) },
            "asmie_sandbox_lock",
        )?;
        Ok(status)
    }

    // ========================================================================
    // 3. Constrained Decoding Grammar (JSON / ENUM FSM)
    // ========================================================================

    pub struct Grammar {
        raw: Box<ffi::asmie_grammar_t>,
        _c_strings: Vec<CString>,
        _c_ptrs: Box<[*const c_char]>,
    }

    unsafe impl Send for Grammar {}

    impl Grammar {
        pub fn json() -> Result<Self, Error> {
            let mut raw = Box::new(unsafe { MaybeUninit::<ffi::asmie_grammar_t>::zeroed().assume_init() });
            check_status(
                unsafe { ffi::asmie_grammar_init_json(raw.as_mut()) },
                "asmie_grammar_init_json",
            )?;
            Ok(Self {
                raw,
                _c_strings: Vec::new(),
                _c_ptrs: Vec::new().into_boxed_slice(),
            })
        }

        pub fn enumeration<S: AsRef<str>>(choices: &[S]) -> Result<Self, Error> {
            if choices.is_empty() || choices.len() > u32::MAX as usize {
                return Err(Error::new("Grammar::enumeration", Status::InvalidArg));
            }
            let mut c_strings = Vec::with_capacity(choices.len());
            let mut ptrs = Vec::with_capacity(choices.len());
            for ch in choices {
                let cs = CString::new(ch.as_ref())
                    .map_err(|_| Error::new("Grammar::enumeration", Status::InvalidArg))?;
                ptrs.push(cs.as_ptr());
                c_strings.push(cs);
            }
            let c_ptrs = ptrs.into_boxed_slice();
            let mut raw = Box::new(unsafe { MaybeUninit::<ffi::asmie_grammar_t>::zeroed().assume_init() });
            check_status(
                unsafe {
                    ffi::asmie_grammar_init_enum(
                        raw.as_mut(),
                        c_ptrs.as_ptr(),
                        c_ptrs.len() as u32,
                    )
                },
                "asmie_grammar_init_enum",
            )?;
            Ok(Self {
                raw,
                _c_strings: c_strings,
                _c_ptrs: c_ptrs,
            })
        }

        pub fn reset(&mut self) {
            unsafe { ffi::asmie_grammar_reset(self.raw.as_mut()) };
        }

        pub fn is_complete(&self) -> bool {
            self.raw.complete != 0
        }

        pub fn is_failed(&self) -> bool {
            self.raw.failed != 0
        }

        pub(crate) fn as_raw_mut(&mut self) -> *mut ffi::asmie_grammar_t {
            self.raw.as_mut() as *mut ffi::asmie_grammar_t
        }
    }

    // ========================================================================
    // 4. Fluent Builders (`LoadOptions`, `ContextParams`, `GenParams`)
    // ========================================================================

    #[derive(Clone, Debug)]
    pub struct LoadOptions {
        raw: ffi::asmie_load_options_t,
        config_json_path: Option<String>,
        tokenizer_path: Option<String>,
    }

    impl Default for LoadOptions {
        fn default() -> Self {
            Self {
                raw: unsafe { ffi::asmie_load_default_options() },
                config_json_path: None,
                tokenizer_path: None,
            }
        }
    }

    impl LoadOptions {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn format(mut self, fmt: ffi::asmie_format_t) -> Self {
            self.raw.format = fmt;
            self
        }

        pub fn use_mmap(mut self, enabled: bool) -> Self {
            self.raw.use_mmap = u32::from(enabled);
            self
        }

        pub fn stream_layers(mut self, enabled: bool) -> Self {
            self.raw.stream_layers = u32::from(enabled);
            self
        }

        pub fn verify_crc(mut self, enabled: bool) -> Self {
            self.raw.verify_crc = u32::from(enabled);
            self
        }

        pub fn verify_sha256(mut self, enabled: bool) -> Self {
            self.raw.verify_sha256 = u32::from(enabled);
            self
        }

        pub fn expected_sha256(mut self, digest: [u8; 32]) -> Self {
            self.raw.verify_sha256 = 1;
            self.raw.expected_sha256 = digest;
            self
        }

        pub fn expected_sha256_hex(self, hex: &str) -> Result<Self, Error> {
            Ok(self.expected_sha256(parse_sha256_hex(hex)?))
        }

        pub fn config_json(mut self, path: impl Into<String>) -> Self {
            self.config_json_path = Some(path.into());
            self
        }

        pub fn tokenizer(mut self, path: impl Into<String>) -> Self {
            self.tokenizer_path = Some(path.into());
            self
        }

        fn to_raw_with_guards(
            &self,
        ) -> Result<(ffi::asmie_load_options_t, Option<CString>, Option<CString>), Error> {
            let mut raw = self.raw;
            let cfg_c = match &self.config_json_path {
                Some(s) => Some(
                    CString::new(s.as_str())
                        .map_err(|_| Error::new("LoadOptions::config_json", Status::InvalidArg))?,
                ),
                None => None,
            };
            let tok_c = match &self.tokenizer_path {
                Some(s) => Some(
                    CString::new(s.as_str())
                        .map_err(|_| Error::new("LoadOptions::tokenizer", Status::InvalidArg))?,
                ),
                None => None,
            };
            raw.config_json_path = cfg_c.as_ref().map_or(ptr::null(), |c| c.as_ptr());
            raw.tokenizer_path = tok_c.as_ref().map_or(ptr::null(), |c| c.as_ptr());
            Ok((raw, cfg_c, tok_c))
        }
    }

    #[derive(Clone, Copy)]
    pub struct ContextParams {
        raw: ffi::asmie_ctx_params_t,
    }

    impl Default for ContextParams {
        fn default() -> Self {
            let mut raw = unsafe { ffi::asmie_ctx_default_params() };
            // Enable auto-zeroization by default in Rust RAII bindings.
            raw.flags |= ffi::ASMIE_CTX_FLAG_ZEROIZE_ON_FREE;
            Self { raw }
        }
    }

    impl ContextParams {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn max_seq_len(mut self, v: u32) -> Self {
            self.raw.max_seq_len = v;
            self
        }

        pub fn max_batch_tokens(mut self, v: u32) -> Self {
            self.raw.max_batch_tokens = v;
            self
        }

        pub fn n_threads(mut self, v: u32) -> Self {
            self.raw.n_threads = v;
            self
        }

        pub fn kv_sink_len(mut self, v: u32) -> Self {
            self.raw.kv_sink_len = v;
            self
        }

        pub fn kv_dtype(mut self, dt: ffi::asmie_dtype_t) -> Self {
            self.raw.kv_dtype = dt;
            self
        }

        pub fn isa_force_mask(mut self, mask: u64) -> Self {
            self.raw.isa_force_mask = mask;
            self
        }

        pub fn enable_fused_ops(mut self, enabled: bool) -> Self {
            self.raw.enable_fused_ops = u32::from(enabled);
            self
        }

        pub fn zeroize_on_free(mut self, enabled: bool) -> Self {
            if enabled {
                self.raw.flags |= ffi::ASMIE_CTX_FLAG_ZEROIZE_ON_FREE;
            } else {
                self.raw.flags &= !ffi::ASMIE_CTX_FLAG_ZEROIZE_ON_FREE;
            }
            self
        }

        pub fn profile(mut self, enabled: bool) -> Self {
            if enabled {
                self.raw.flags |= ffi::ASMIE_CTX_FLAG_PROFILE;
            } else {
                self.raw.flags &= !ffi::ASMIE_CTX_FLAG_PROFILE;
            }
            self
        }

        pub fn turboquant_kv(mut self, enabled: bool) -> Self {
            if enabled {
                self.raw.flags |= ffi::ASMIE_CTX_FLAG_TURBOQUANT_KV;
            } else {
                self.raw.flags &= !ffi::ASMIE_CTX_FLAG_TURBOQUANT_KV;
            }
            self
        }

        pub fn adaptive_turboquant(mut self, enabled: bool) -> Self {
            if enabled {
                self.raw.flags |= ffi::ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT;
            } else {
                self.raw.flags &= !ffi::ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT;
            }
            self
        }

        pub fn repack_weights(mut self, enabled: bool) -> Self {
            if enabled {
                self.raw.flags |= ffi::ASMIE_CTX_FLAG_REPACK_WEIGHTS;
            } else {
                self.raw.flags &= !ffi::ASMIE_CTX_FLAG_REPACK_WEIGHTS;
            }
            self
        }

        pub fn fast_tokenizer(mut self, enabled: bool) -> Self {
            if enabled {
                self.raw.flags |= ffi::ASMIE_CTX_FLAG_FAST_TOKENIZER;
            } else {
                self.raw.flags &= !ffi::ASMIE_CTX_FLAG_FAST_TOKENIZER;
            }
            self
        }

        pub fn flash_attn_v2(mut self, enabled: bool) -> Self {
            if enabled {
                self.raw.flags |= ffi::ASMIE_CTX_FLAG_FLASH_ATTN_V2;
            } else {
                self.raw.flags &= !ffi::ASMIE_CTX_FLAG_FLASH_ATTN_V2;
            }
            self
        }

        pub fn speculative_mode(mut self, mode: ffi::asmie_spec_mode_t, draft_k: u32) -> Self {
            self.raw.spec.mode = mode;
            self.raw.spec.draft_k = draft_k;
            self
        }

        pub(crate) fn as_raw(&self) -> &ffi::asmie_ctx_params_t {
            &self.raw
        }
    }

    #[derive(Clone, Copy)]
    pub struct GenParams {
        raw: ffi::asmie_gen_params_t,
    }

    impl Default for GenParams {
        fn default() -> Self {
            Self {
                raw: unsafe { ffi::asmie_gen_default_params() },
            }
        }
    }

    impl GenParams {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn max_new_tokens(mut self, n: u32) -> Self {
            self.raw.max_new_tokens = n;
            self
        }

        pub fn stop_token_id(mut self, id: i32) -> Self {
            self.raw.stop_token_id = id;
            self
        }

        pub fn temperature(mut self, t: f32) -> Self {
            self.raw.sampler.temperature = t;
            self
        }

        pub fn top_k(mut self, k: u32) -> Self {
            self.raw.sampler.top_k = k;
            self
        }

        pub fn top_p(mut self, p: f32) -> Self {
            self.raw.sampler.top_p = p;
            self
        }

        pub fn min_p(mut self, p: f32) -> Self {
            self.raw.sampler.min_p = p;
            self
        }

        pub fn repeat_penalty(mut self, r: f32, last_n: u32) -> Self {
            self.raw.sampler.repeat_penalty = r;
            self.raw.sampler.repeat_last_n = last_n;
            self
        }

        pub fn seed(mut self, s: u64) -> Self {
            self.raw.sampler.seed = s;
            self
        }

        pub(crate) fn raw_copy(&self) -> ffi::asmie_gen_params_t {
            self.raw
        }
    }

    // ========================================================================
    // 5. RAII Model Handle (Immutable After Load -> Send + Sync)
    // ========================================================================

    pub struct Model {
        raw: Box<ffi::asmie_model_t>,
        _mem_backing: Option<Box<[u8]>>,
    }

    // Per ASMIE invariant #6, a loaded `const asmie_model_t` is immutable and
    // safely shared across concurrent contexts on separate threads.
    unsafe impl Send for Model {}
    unsafe impl Sync for Model {}

    impl Model {
        pub fn load_file<P: AsRef<Path>>(path: P, opts: &LoadOptions) -> Result<Self, Error> {
            let path_str = path
                .as_ref()
                .to_str()
                .ok_or_else(|| Error::new("Model::load_file", Status::InvalidArg))?;
            let c_path = CString::new(path_str)
                .map_err(|_| Error::new("Model::load_file", Status::InvalidArg))?;
            let (raw_opts, _g1, _g2) = opts.to_raw_with_guards()?;

            let mut raw = Box::new(MaybeUninit::<ffi::asmie_model_t>::zeroed());
            check_status(
                unsafe { ffi::asmie_model_load_file(raw.as_mut_ptr(), c_path.as_ptr(), &raw_opts) },
                "asmie_model_load_file",
            )?;
            let raw_init = unsafe { Box::from_raw(Box::into_raw(raw) as *mut ffi::asmie_model_t) };
            Ok(Self {
                raw: raw_init,
                _mem_backing: None,
            })
        }

        pub fn load_memory(bytes: Vec<u8>, opts: &LoadOptions) -> Result<Self, Error> {
            if bytes.is_empty() {
                return Err(Error::new("Model::load_memory", Status::InvalidArg));
            }
            let (raw_opts, _g1, _g2) = opts.to_raw_with_guards()?;
            let backing = bytes.into_boxed_slice();
            let mut io = MaybeUninit::<ffi::asmie_io_t>::zeroed();
            check_status(
                unsafe {
                    ffi::asmie_io_from_memory(
                        io.as_mut_ptr(),
                        backing.as_ptr() as *const c_void,
                        backing.len(),
                        ffi::ASMIE_IO_FLAG_READONLY | ffi::ASMIE_IO_FLAG_XIP,
                    )
                },
                "asmie_io_from_memory",
            )?;
            let io_init = unsafe { io.assume_init() };

            let mut raw = Box::new(MaybeUninit::<ffi::asmie_model_t>::zeroed());
            check_status(
                unsafe { ffi::asmie_model_load_io(raw.as_mut_ptr(), &io_init, &raw_opts) },
                "asmie_model_load_io",
            )?;
            let raw_init = unsafe { Box::from_raw(Box::into_raw(raw) as *mut ffi::asmie_model_t) };
            Ok(Self {
                raw: raw_init,
                _mem_backing: Some(backing),
            })
        }

        pub fn config(&self) -> &ModelConfig {
            &self.raw.cfg
        }

        pub fn format(&self) -> ffi::asmie_format_t {
            self.raw.format_id
        }

        pub fn format_name(&self) -> &'static str {
            format_name(self.raw.format_id)
        }

        pub fn sha256(&self) -> Result<[u8; 32], Error> {
            let mut digest = [0u8; 32];
            check_status(
                unsafe {
                    ffi::asmie_io_sha256(
                        &self.raw.io,
                        0,
                        self.raw.io.size,
                        digest.as_mut_ptr(),
                    )
                },
                "asmie_io_sha256",
            )?;
            Ok(digest)
        }

        pub fn sha256_hex(&self) -> Result<String, Error> {
            Ok(sha256_to_hex(&self.sha256()?))
        }

        pub fn estimate_memory(&self, params: &ContextParams) -> Result<MemoryBudget, Error> {
            let mut budget = MemoryBudget::default();
            check_status(
                unsafe {
                    ffi::asmie_ctx_estimate_memory(
                        self.raw.as_ref(),
                        params.as_raw(),
                        &mut budget,
                    )
                },
                "asmie_ctx_estimate_memory",
            )?;
            Ok(budget)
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
                    ffi::asmie_tokenize(
                        &self.raw.tokenizer,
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
                    check_status(st, "asmie_tokenize")?;
                }
                cap = if count > cap {
                    count.saturating_add(16)
                } else {
                    cap.saturating_mul(2).saturating_add(32)
                };
            }
            Err(Error::new("asmie_tokenize", Status::Bounds))
        }

        pub fn detokenize(&self, token_id: i32) -> Result<String, Error> {
            let mut buf = [0u8; 256];
            let mut out_len: usize = 0;
            let st = unsafe {
                ffi::asmie_detokenize(
                    &self.raw.tokenizer,
                    token_id,
                    buf.as_mut_ptr() as *mut c_char,
                    buf.len(),
                    &mut out_len,
                )
            };
            if st == ffi::ASMIE_OK {
                return Ok(String::from_utf8_lossy(&buf[..out_len]).into_owned());
            }
            if st == ffi::ASMIE_ERR_BOUNDS && out_len > buf.len() {
                let mut big = vec![0u8; out_len + 1];
                check_status(
                    unsafe {
                        ffi::asmie_detokenize(
                            &self.raw.tokenizer,
                            token_id,
                            big.as_mut_ptr() as *mut c_char,
                            big.len(),
                            &mut out_len,
                        )
                    },
                    "asmie_detokenize",
                )?;
                return Ok(String::from_utf8_lossy(&big[..out_len]).into_owned());
            }
            check_status(st, "asmie_detokenize")?;
            Ok(String::new())
        }

        pub fn export_asmie<P: AsRef<Path>>(
            &self,
            out_path: P,
            tensor_align: u32,
            flags: u32,
        ) -> Result<(), Error> {
            let s = out_path
                .as_ref()
                .to_str()
                .ok_or_else(|| Error::new("Model::export_asmie", Status::InvalidArg))?;
            let c_out = CString::new(s)
                .map_err(|_| Error::new("Model::export_asmie", Status::InvalidArg))?;
            check_status(
                unsafe {
                    ffi::asmie_native_export_file(
                        self.raw.as_ref(),
                        c_out.as_ptr(),
                        tensor_align.max(16),
                        flags,
                    )
                },
                "asmie_native_export_file",
            )
        }

        pub(crate) fn as_raw(&self) -> *const ffi::asmie_model_t {
            self.raw.as_ref() as *const ffi::asmie_model_t
        }

        pub(crate) fn tokenizer_raw(&self) -> *const ffi::asmie_tokenizer_t {
            &self.raw.tokenizer as *const ffi::asmie_tokenizer_t
        }
    }

    impl Drop for Model {
        fn drop(&mut self) {
            unsafe {
                ffi::asmie_model_free(self.raw.as_mut());
            }
        }
    }

    // ========================================================================
    // 6. RAII Execution Context (Borrows &'m Model, Auto-Zeroizes on Drop!)
    // ========================================================================

    pub struct Context<'m> {
        raw: NonNull<ffi::asmie_ctx_t>,
        model: &'m Model,
        _not_sync: PhantomData<*mut ffi::asmie_ctx_t>,
    }

    unsafe impl<'m> Send for Context<'m> {}

    struct CallbackBridge<'a, F: FnMut(i32, &str) -> bool> {
        cb: Option<&'a mut F>,
        collector: Option<&'a mut String>,
        panic_payload: Option<Box<dyn Any + Send>>,
    }

    unsafe extern "C" fn token_trampoline<F: FnMut(i32, &str) -> bool>(
        token_id: i32,
        piece: *const c_char,
        piece_len: usize,
        user_ctx: *mut c_void,
    ) -> c_int {
        if user_ctx.is_null() {
            return 0;
        }
        let bridge = &mut *(user_ctx as *mut CallbackBridge<'_, F>);
        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            let bytes = if piece.is_null() || piece_len == 0 {
                &[][..]
            } else {
                core::slice::from_raw_parts(piece as *const u8, piece_len)
            };
            let s = String::from_utf8_lossy(bytes);
            if let Some(col) = bridge.collector.as_deref_mut() {
                col.push_str(&s);
            }
            if let Some(cb) = bridge.cb.as_deref_mut() {
                if !cb(token_id, &s) {
                    return 1;
                }
            }
            0
        }));
        match res {
            Ok(rc) => rc,
            Err(payload) => {
                bridge.panic_payload = Some(payload);
                1
            }
        }
    }

    impl<'m> Context<'m> {
        pub fn new(model: &'m Model, params: &ContextParams) -> Result<Self, Error> {
            let mut raw_ptr: *mut ffi::asmie_ctx_t = ptr::null_mut();
            check_status(
                unsafe { ffi::asmie_ctx_create(&mut raw_ptr, model.as_raw(), params.as_raw()) },
                "asmie_ctx_create",
            )?;
            let raw = NonNull::new(raw_ptr)
                .ok_or_else(|| Error::new("asmie_ctx_create", Status::Internal))?;
            Ok(Self {
                raw,
                model,
                _not_sync: PhantomData,
            })
        }

        pub fn reset_kv(&mut self) {
            unsafe { ffi::asmie_ctx_reset_kv(self.raw.as_ptr()) };
        }

        pub fn zeroize(&mut self) {
            unsafe { ffi::asmie_ctx_zeroize(self.raw.as_ptr()) };
        }

        pub fn backend_name(&self) -> &'static str {
            let p = unsafe { (*self.raw.as_ptr()).kops.backend_name };
            if p.is_null() {
                return "unknown";
            }
            unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("unknown")
        }

        pub fn active_isa(&self) -> u64 {
            unsafe { (*self.raw.as_ptr()).kops.active_isa }
        }

        pub fn perf_stats(&self) -> PerfStats {
            unsafe { (*self.raw.as_ptr()).perf }
        }

        pub fn op_profile(&self) -> Result<OpProfile, Error> {
            let mut prof = OpProfile::default();
            check_status(
                unsafe { ffi::asmie_ctx_get_profile(self.raw.as_ptr(), &mut prof) },
                "asmie_ctx_get_profile",
            )?;
            Ok(prof)
        }

        pub fn reset_profile(&mut self) {
            unsafe { ffi::asmie_ctx_reset_profile(self.raw.as_ptr()) };
        }

        /// Copy the L2-normalized post-final-norm hidden state from the last forward pass.
        pub fn embedding(&self) -> Result<Vec<f32>, Error> {
            let dim = self.model.config().hidden_size;
            let mut out = vec![0.0f32; dim as usize];
            let mut out_dim: u32 = 0;
            check_status(
                unsafe {
                    ffi::asmie_ctx_get_embedding(
                        self.raw.as_ptr(),
                        out.as_mut_ptr(),
                        dim,
                        &mut out_dim,
                    )
                },
                "asmie_ctx_get_embedding",
            )?;
            out.truncate(out_dim as usize);
            Ok(out)
        }

        pub fn eval_token(&mut self, token_id: i32, pos: u32) -> Result<Vec<f32>, Error> {
            let mut logits_ptr: *mut f32 = ptr::null_mut();
            check_status(
                unsafe { ffi::asmie_eval_token(self.raw.as_ptr(), token_id, pos, &mut logits_ptr) },
                "asmie_eval_token",
            )?;
            let vocab = self.model.config().vocab_size as usize;
            if logits_ptr.is_null() || vocab == 0 {
                return Ok(Vec::new());
            }
            let slice = unsafe { core::slice::from_raw_parts(logits_ptr, vocab) };
            Ok(slice.to_vec())
        }

        pub fn eval_batch(&mut self, tokens: &[i32], pos0: u32) -> Result<Vec<f32>, Error> {
            if tokens.is_empty() || tokens.len() > u32::MAX as usize {
                return Err(Error::new("Context::eval_batch", Status::InvalidArg));
            }
            let mut logits_ptr: *mut f32 = ptr::null_mut();
            check_status(
                unsafe {
                    ffi::asmie_eval_batch(
                        self.raw.as_ptr(),
                        tokens.as_ptr(),
                        tokens.len() as u32,
                        pos0,
                        &mut logits_ptr,
                    )
                },
                "asmie_eval_batch",
            )?;
            let vocab = self.model.config().vocab_size as usize;
            if logits_ptr.is_null() || vocab == 0 {
                return Ok(Vec::new());
            }
            let slice = unsafe { core::slice::from_raw_parts(logits_ptr, vocab) };
            Ok(slice.to_vec())
        }

        pub fn generate_tokens(
            &mut self,
            prompt_tokens: &[i32],
            params: &GenParams,
            grammar: Option<&mut Grammar>,
        ) -> Result<Vec<i32>, Error> {
            if prompt_tokens.len() > u32::MAX as usize {
                return Err(Error::new("Context::generate_tokens", Status::InvalidArg));
            }
            let mut gp = params.raw_copy();
            if gp.max_new_tokens == 0 {
                return Ok(Vec::new());
            }
            if let Some(g) = grammar {
                gp.sampler.grammar = g.as_raw_mut();
                gp.sampler.grammar_tok = self.model.tokenizer_raw();
            }
            let mut out = vec![0i32; gp.max_new_tokens as usize];
            let mut n_gen: u32 = 0;
            let dummy: i32 = 0;
            let p_ptr = if prompt_tokens.is_empty() {
                &dummy as *const i32
            } else {
                prompt_tokens.as_ptr()
            };
            check_status(
                unsafe {
                    ffi::asmie_generate_tokens(
                        self.raw.as_ptr(),
                        p_ptr,
                        prompt_tokens.len() as u32,
                        &gp,
                        out.as_mut_ptr(),
                        &mut n_gen,
                    )
                },
                "asmie_generate_tokens",
            )?;
            out.truncate(n_gen as usize);
            Ok(out)
        }

        pub fn generate_text(
            &mut self,
            prompt: &str,
            params: &GenParams,
            grammar: Option<&mut Grammar>,
        ) -> Result<String, Error> {
            self.generate_text_stream(prompt, params, grammar, |_, _| true)
        }

        pub fn generate_text_stream<F: FnMut(i32, &str) -> bool>(
            &mut self,
            prompt: &str,
            params: &GenParams,
            grammar: Option<&mut Grammar>,
            mut on_token: F,
        ) -> Result<String, Error> {
            let mut gp = params.raw_copy();
            if gp.max_new_tokens == 0 {
                return Ok(String::new());
            }
            if let Some(g) = grammar {
                gp.sampler.grammar = g.as_raw_mut();
                gp.sampler.grammar_tok = self.model.tokenizer_raw();
            }
            let mut collected = String::new();
            let mut bridge = CallbackBridge {
                cb: Some(&mut on_token),
                collector: Some(&mut collected),
                panic_payload: None,
            };
            gp.on_token = Some(token_trampoline::<F>);
            gp.user_ctx = (&mut bridge as *mut CallbackBridge<'_, F>) as *mut c_void;

            let p_ptr = if prompt.is_empty() {
                c"".as_ptr()
            } else {
                prompt.as_ptr() as *const c_char
            };
            let st = unsafe {
                ffi::asmie_generate_text(self.raw.as_ptr(), p_ptr, prompt.len(), &gp)
            };
            if let Some(payload) = bridge.panic_payload.take() {
                panic::resume_unwind(payload);
            }
            check_status(st, "asmie_generate_text")?;
            Ok(collected)
        }

        /// Hot-swap a LoRA adapter onto this context. Caller must call `detach_lora()`
        /// (or use `with_lora()`) before dropping `lora`.
        pub fn attach_lora(&mut self, lora: &crate::Lora) -> Result<(), Error> {
            check_status(
                unsafe { ffi::asmie_ctx_attach_lora(self.raw.as_ptr(), lora.as_raw()) },
                "asmie_ctx_attach_lora",
            )
        }

        /// Detach any currently attached LoRA adapter (restores 0% overhead base path).
        pub fn detach_lora(&mut self) {
            unsafe { ffi::asmie_ctx_detach_lora(self.raw.as_ptr()) };
        }

        /// Scoped LoRA attachment guaranteeing automatic detach even on early return or panic.
        pub fn with_lora<R, F: FnOnce(&mut Self) -> R>(
            &mut self,
            lora: &crate::Lora,
            f: F,
        ) -> Result<R, Error> {
            self.attach_lora(lora)?;
            struct DetachGuard<'a, 'm>(&'a mut Context<'m>);
            impl Drop for DetachGuard<'_, '_> {
                fn drop(&mut self) {
                    self.0.detach_lora();
                }
            }
            let guard = DetachGuard(self);
            Ok(f(guard.0))
        }

        /// Exact byte size required to snapshot active KV + recurrent state.
        pub fn prefix_size(&self) -> usize {
            unsafe { ffi::asmie_ctx_prefix_size(self.raw.as_ptr()) }
        }

        /// Serialize active KV cache + recurrent state + CRC32 into an `ASPX` snapshot.
        pub fn prefix_save(&self) -> Result<Vec<u8>, Error> {
            let sz = self.prefix_size();
            if sz == 0 {
                return Err(Error::new("asmie_ctx_prefix_size", Status::State));
            }
            let mut buf = vec![0u8; sz];
            let mut out_bytes: usize = 0;
            check_status(
                unsafe {
                    ffi::asmie_ctx_prefix_save(
                        self.raw.as_ptr(),
                        buf.as_mut_ptr(),
                        buf.len(),
                        &mut out_bytes,
                    )
                },
                "asmie_ctx_prefix_save",
            )?;
            buf.truncate(out_bytes);
            Ok(buf)
        }

        /// Validate CRC32 & model geometry, then restore an `ASPX` prefix snapshot.
        pub fn prefix_restore(&mut self, snapshot: &[u8]) -> Result<(), Error> {
            if snapshot.is_empty() {
                return Err(Error::new("asmie_ctx_prefix_restore", Status::InvalidArg));
            }
            check_status(
                unsafe {
                    ffi::asmie_ctx_prefix_restore(
                        self.raw.as_ptr(),
                        snapshot.as_ptr(),
                        snapshot.len(),
                    )
                },
                "asmie_ctx_prefix_restore",
            )
        }

        /// Training-free lossless N-gram / suffix prompt-lookup speculative decoding.
        pub fn generate_speculative_ngram<F: FnMut(i32, &str) -> bool>(
            &mut self,
            prompt_tokens: &[i32],
            max_new_tokens: u32,
            ngram_len: u32,
            draft_k: u32,
            params: &GenParams,
            mut on_token: F,
        ) -> Result<(String, crate::SpecStats), Error> {
            let gp = params.raw_copy();
            let mut collected = String::new();
            let mut bridge = CallbackBridge {
                cb: Some(&mut on_token),
                collector: Some(&mut collected),
                panic_payload: None,
            };
            let dummy: i32 = 0;
            let p_ptr = if prompt_tokens.is_empty() {
                &dummy as *const i32
            } else {
                prompt_tokens.as_ptr()
            };
            let mut stats = crate::SpecStats::default();
            let st = unsafe {
                ffi::asmie_generate_speculative_ngram(
                    self.raw.as_ptr(),
                    p_ptr,
                    prompt_tokens.len(),
                    max_new_tokens,
                    ngram_len,
                    draft_k,
                    &gp.sampler,
                    Some(token_trampoline::<F>),
                    (&mut bridge as *mut CallbackBridge<'_, F>) as *mut c_void,
                    &mut stats,
                )
            };
            if let Some(payload) = bridge.panic_payload.take() {
                panic::resume_unwind(payload);
            }
            check_status(st, "asmie_generate_speculative_ngram")?;
            Ok((collected, stats))
        }

        /// Feed an external FP32 multimodal embedding vector into the forward pass at `pos`.
        pub fn eval_embedding(&mut self, emb_vec: &[f32], pos: u32) -> Result<Vec<f32>, Error> {
            if emb_vec.is_empty() || emb_vec.len() > u32::MAX as usize {
                return Err(Error::new("Context::eval_embedding", Status::InvalidArg));
            }
            let vocab = self.model.config().vocab_size as usize;
            let mut logits = vec![0.0f32; vocab];
            let l_ptr = if vocab == 0 {
                ptr::null_mut()
            } else {
                logits.as_mut_ptr()
            };
            check_status(
                unsafe {
                    ffi::asmie_eval_embedding(
                        self.raw.as_ptr(),
                        emb_vec.as_ptr(),
                        emb_vec.len() as u32,
                        pos,
                        l_ptr,
                    )
                },
                "asmie_eval_embedding",
            )?;
            Ok(logits)
        }

        pub fn set_tok_index(&mut self, idx: Option<&crate::TokIndex<'_>>) -> Result<(), Error> {
            let p = idx.map_or(ptr::null(), crate::TokIndex::as_raw);
            check_status(
                unsafe { ffi::asmie_ctx_set_tok_index(self.raw.as_ptr(), p) },
                "asmie_ctx_set_tok_index",
            )
        }

        pub fn set_grammar_cache(
            &mut self,
            cache: Option<&crate::GrammarCache<'_>>,
        ) -> Result<(), Error> {
            let p = cache.map_or(ptr::null(), crate::GrammarCache::as_raw);
            check_status(
                unsafe { ffi::asmie_ctx_set_grammar_cache(self.raw.as_ptr(), p) },
                "asmie_ctx_set_grammar_cache",
            )
        }

        pub fn set_adaptive_kv(&mut self, cfg: Option<&crate::AdaptiveKvConfig>) -> Result<(), Error> {
            let p = cfg.map_or(ptr::null(), |c| c as *const crate::AdaptiveKvConfig);
            check_status(
                unsafe { ffi::asmie_ctx_set_adaptive_kv(self.raw.as_ptr(), p) },
                "asmie_ctx_set_adaptive_kv",
            )
        }

        pub fn set_sampler_ext(&mut self, ext: Option<&crate::SamplerExt>) -> Result<(), Error> {
            let p = ext.map_or(ptr::null(), |e| e as *const crate::SamplerExt);
            check_status(
                unsafe { ffi::asmie_ctx_set_sampler_ext(self.raw.as_ptr(), p) },
                "asmie_ctx_set_sampler_ext",
            )
        }

        pub fn generate_speculative_tree<F: FnMut(i32, &str) -> bool>(
            &mut self,
            prompt_tokens: &[i32],
            max_new_tokens: u32,
            tcfg: Option<&crate::SpecTreeConfig>,
            params: &GenParams,
            mut on_token: F,
        ) -> Result<(String, crate::SpecStats), Error> {
            let gp = params.raw_copy();
            let mut collected = String::new();
            let mut bridge = CallbackBridge {
                cb: Some(&mut on_token),
                collector: Some(&mut collected),
                panic_payload: None,
            };
            let dummy: i32 = 0;
            let p_ptr = if prompt_tokens.is_empty() {
                &dummy as *const i32
            } else {
                prompt_tokens.as_ptr()
            };
            let tc_ptr = tcfg.map_or(ptr::null(), |c| c as *const crate::SpecTreeConfig);
            let mut stats = crate::SpecStats::default();
            let st = unsafe {
                ffi::asmie_generate_speculative_tree(
                    self.raw.as_ptr(),
                    p_ptr,
                    prompt_tokens.len(),
                    max_new_tokens,
                    tc_ptr,
                    &gp.sampler,
                    Some(token_trampoline::<F>),
                    (&mut bridge as *mut CallbackBridge<'_, F>) as *mut c_void,
                    &mut stats,
                )
            };
            if let Some(payload) = bridge.panic_payload.take() {
                panic::resume_unwind(payload);
            }
            check_status(st, "asmie_generate_speculative_tree")?;
            Ok((collected, stats))
        }

        pub(crate) fn as_raw(&self) -> *const ffi::asmie_ctx_t {
            self.raw.as_ptr() as *const ffi::asmie_ctx_t
        }

        pub(crate) fn as_raw_mut(&mut self) -> *mut ffi::asmie_ctx_t {
            self.raw.as_ptr()
        }
    }

    impl Drop for Context<'_> {
        fn drop(&mut self) {
            unsafe {
                ffi::asmie_ctx_detach_lora(self.raw.as_ptr());
                // Guarantee deterministic secret zeroization on every drop.
                ffi::asmie_ctx_zeroize(self.raw.as_ptr());
                ffi::asmie_ctx_destroy(self.raw.as_ptr());
            }
        }
    }
}

#[cfg(feature = "std")]
pub use hosted::*;
