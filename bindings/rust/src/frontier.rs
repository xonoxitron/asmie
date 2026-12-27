//! Safe `#![no_std]`-compatible and `std` RAII wrappers for ASMIE v0.4.1 Frontier
//! & Multimodal primitives (`asmie_frontier.h`, `asmie_multimodal.h`):
//! - FWHT & `TurboQuant` 3-bit KV compression
//! - OCP MXFP4 (E8M0 + E2M1) quantization & SIMD GEMV
//! - Gated `DeltaNet` linear-time recurrent attention step
//! - Hot-swappable `.asml` LoRA adapters (with `Drop` cleanup)
//! - Audio log-Mel spectrogram (FP32 & PCM16), Vision RGB888 patch embedding,
//!   and cross-modal linear projection.

use core::ffi::{c_void, CStr};
use core::ptr;

use crate::ffi;

pub type SpecStats = ffi::asmie_spec_stats_t;
pub type MelConfig = ffi::asmie_mel_config_t;
pub type VisionConfig = ffi::asmie_vision_config_t;

/// Return active frontier SIMD acceleration tier label (e.g. "x86_64-avx2-frontier").
pub fn frontier_backend_name() -> &'static str {
    let p = unsafe { ffi::asmie_frontier_backend_name() };
    if p.is_null() {
        return "unknown";
    }
    unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("unknown")
}

/// In-place orthonormal randomized Fast Walsh-Hadamard Transform (power-of-2 length).
pub fn fwht_f32(x: &mut [f32], seed: u64) -> Result<(), ffi::asmie_status_t> {
    if x.is_empty() || x.len() > u32::MAX as usize {
        return Err(ffi::ASMIE_ERR_INVALID_ARG);
    }
    let st = unsafe { ffi::asmie_fwht_f32(x.as_mut_ptr(), x.len() as u32, seed) };
    if st == ffi::ASMIE_OK {
        Ok(())
    } else {
        Err(st)
    }
}

/// Exact packed byte size for a `d`-dimensional TurboQuant 3-bit KV vector.
pub fn turboquant_packed_bytes(d: u32) -> usize {
    unsafe { ffi::asmie_turboquant_packed_bytes(d) as usize }
}

/// Pack a pre-rotated FP32 vector into 3-bit TurboQuant codes (zero allocation).
pub fn turboquant_pack_3bit_into(
    dst: &mut [u8],
    src_rotated: &[f32],
) -> Result<usize, ffi::asmie_status_t> {
    if src_rotated.is_empty() || src_rotated.len() > u32::MAX as usize {
        return Err(ffi::ASMIE_ERR_INVALID_ARG);
    }
    let d = src_rotated.len() as u32;
    let need = turboquant_packed_bytes(d);
    if need == 0 || dst.len() < need {
        return Err(ffi::ASMIE_ERR_BOUNDS);
    }
    let st = unsafe { ffi::asmie_turboquant_pack_3bit(dst.as_mut_ptr(), src_rotated.as_ptr(), d) };
    if st == ffi::ASMIE_OK {
        Ok(need)
    } else {
        Err(st)
    }
}

/// Inner product `<q_rotated, dequant(k_packed)>` directly from 3-bit TurboQuant codes.
pub fn turboquant_dot_3bit(q_rotated: &[f32], k_packed: &[u8]) -> f32 {
    if q_rotated.is_empty() || q_rotated.len() > u32::MAX as usize {
        return 0.0;
    }
    let d = q_rotated.len() as u32;
    let need = turboquant_packed_bytes(d);
    if need == 0 || k_packed.len() < need {
        return 0.0;
    }
    unsafe { ffi::asmie_turboquant_dot_3bit(q_rotated.as_ptr(), k_packed.as_ptr(), d) }
}

/// Unpack 3-bit TurboQuant codes back into rotated FP32 values (zero allocation).
pub fn turboquant_unpack_3bit_into(
    dst_rotated: &mut [f32],
    src_packed: &[u8],
) -> Result<(), ffi::asmie_status_t> {
    if dst_rotated.is_empty() || dst_rotated.len() > u32::MAX as usize {
        return Err(ffi::ASMIE_ERR_INVALID_ARG);
    }
    let d = dst_rotated.len() as u32;
    let need = turboquant_packed_bytes(d);
    if need == 0 || src_packed.len() < need {
        return Err(ffi::ASMIE_ERR_BOUNDS);
    }
    let st = unsafe {
        ffi::asmie_turboquant_unpack_3bit(dst_rotated.as_mut_ptr(), src_packed.as_ptr(), d)
    };
    if st == ffi::ASMIE_OK {
        Ok(())
    } else {
        Err(st)
    }
}

/// Quantize `src` (multiple of 32 floats) into 17-byte OCP MXFP4 blocks (zero allocation).
pub fn quantize_row_mxfp4_into(dst_mxfp4: &mut [u8], src: &[f32]) -> Result<usize, ffi::asmie_status_t> {
    if src.is_empty() || !src.len().is_multiple_of(ffi::ASMIE_QK_MXFP4) {
        return Err(ffi::ASMIE_ERR_INVALID_ARG);
    }
    let need = (src.len() / ffi::ASMIE_QK_MXFP4) * 17;
    if dst_mxfp4.len() < need {
        return Err(ffi::ASMIE_ERR_BOUNDS);
    }
    unsafe {
        ffi::asmie_quantize_row_mxfp4(
            dst_mxfp4.as_mut_ptr() as *mut c_void,
            src.as_ptr(),
            src.len(),
        );
    }
    Ok(need)
}

/// Dequantize OCP MXFP4 blocks back into `dst` (zero allocation).
pub fn dequantize_row_mxfp4_into(dst: &mut [f32], src_mxfp4: &[u8]) -> Result<(), ffi::asmie_status_t> {
    if dst.is_empty() || !dst.len().is_multiple_of(ffi::ASMIE_QK_MXFP4) {
        return Err(ffi::ASMIE_ERR_INVALID_ARG);
    }
    let need = (dst.len() / ffi::ASMIE_QK_MXFP4) * 17;
    if src_mxfp4.len() < need {
        return Err(ffi::ASMIE_ERR_BOUNDS);
    }
    unsafe {
        ffi::asmie_dequantize_row_mxfp4(
            dst.as_mut_ptr(),
            src_mxfp4.as_ptr() as *const c_void,
            dst.len(),
        );
    }
    Ok(())
}

/// Inner product `<w_mxfp4, x>` over `x.len()` elements (multiple of 32).
pub fn vec_dot_mxfp4_f32(w_mxfp4: &[u8], x: &[f32]) -> f32 {
    if x.is_empty() || !x.len().is_multiple_of(ffi::ASMIE_QK_MXFP4) {
        return 0.0;
    }
    let need = (x.len() / ffi::ASMIE_QK_MXFP4) * 17;
    if w_mxfp4.len() < need {
        return 0.0;
    }
    unsafe {
        ffi::asmie_vec_dot_mxfp4_f32(w_mxfp4.as_ptr() as *const c_void, x.as_ptr(), x.len())
    }
}

/// Matrix-vector multiply `y[m] = W_mxfp4[m, k] * x[k]` (zero allocation).
pub fn gemv_mxfp4_f32_into(
    y: &mut [f32],
    w_mxfp4: &[u8],
    x: &[f32],
) -> Result<(), ffi::asmie_status_t> {
    let m = y.len();
    let k = x.len();
    if m == 0 || k == 0 || !k.is_multiple_of(ffi::ASMIE_QK_MXFP4) {
        return Err(ffi::ASMIE_ERR_INVALID_ARG);
    }
    let need = m * (k / ffi::ASMIE_QK_MXFP4) * 17;
    if w_mxfp4.len() < need {
        return Err(ffi::ASMIE_ERR_BOUNDS);
    }
    unsafe {
        ffi::asmie_gemv_mxfp4_f32(
            y.as_mut_ptr(),
            w_mxfp4.as_ptr() as *const c_void,
            x.as_ptr(),
            m,
            k,
        );
    }
    Ok(())
}

/// Gated DeltaNet recurrent attention step updating `state[d_k * d_v]` in-place.
#[allow(clippy::too_many_arguments)]
pub fn deltanet_step_f32_into(
    out: &mut [f32],
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: Option<&[f32]>,
    alpha: f32,
    beta: f32,
) -> Result<(), ffi::asmie_status_t> {
    let d_k = q.len();
    let d_v = v.len();
    if d_k == 0
        || d_v == 0
        || k.len() != d_k
        || out.len() < d_v
        || state.len() < d_k * d_v
        || d_k > u32::MAX as usize
        || d_v > u32::MAX as usize
    {
        return Err(ffi::ASMIE_ERR_INVALID_ARG);
    }
    let gate_ptr = match gate {
        Some(g) => {
            if g.len() < d_v {
                return Err(ffi::ASMIE_ERR_INVALID_ARG);
            }
            g.as_ptr()
        }
        None => ptr::null(),
    };
    let st = unsafe {
        ffi::asmie_deltanet_step_f32(
            out.as_mut_ptr(),
            state.as_mut_ptr(),
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            gate_ptr,
            alpha,
            beta,
            d_k as u32,
            d_v as u32,
        )
    };
    if st == ffi::ASMIE_OK {
        Ok(())
    } else {
        Err(st)
    }
}

/// Exact number of output log-Mel frames for `n_samples` under `cfg`.
pub fn audio_mel_frames(n_samples: usize, cfg: &MelConfig) -> u32 {
    unsafe { ffi::asmie_audio_mel_frames(n_samples, cfg as *const MelConfig) }
}

/// Compute log-Mel spectrogram from FP32 mono audio into caller buffer (zero allocation).
pub fn audio_mel_spectrogram_into(
    out_mel: &mut [f32],
    pcm_f32: &[f32],
    cfg: &MelConfig,
) -> Result<u32, ffi::asmie_status_t> {
    let mut out_frames: u32 = 0;
    let st = unsafe {
        ffi::asmie_audio_mel_spectrogram(
            out_mel.as_mut_ptr(),
            out_mel.len(),
            pcm_f32.as_ptr(),
            pcm_f32.len(),
            cfg as *const MelConfig,
            &mut out_frames,
        )
    };
    if st == ffi::ASMIE_OK {
        Ok(out_frames)
    } else {
        Err(st)
    }
}

/// Compute log-Mel spectrogram from PCM16 mono audio into caller buffer (zero allocation).
pub fn audio_mel_spectrogram_pcm16_into(
    out_mel: &mut [f32],
    pcm16: &[i16],
    cfg: &MelConfig,
) -> Result<u32, ffi::asmie_status_t> {
    let mut out_frames: u32 = 0;
    let st = unsafe {
        ffi::asmie_audio_mel_spectrogram_pcm16(
            out_mel.as_mut_ptr(),
            out_mel.len(),
            pcm16.as_ptr(),
            pcm16.len(),
            cfg as *const MelConfig,
            &mut out_frames,
        )
    };
    if st == ffi::ASMIE_OK {
        Ok(out_frames)
    } else {
        Err(st)
    }
}

/// Encode RGB888 image into patch embeddings with 2D pos-embed + LayerNorm (zero allocation).
pub fn vision_patch_embed_into(
    out_patches: &mut [f32],
    rgb888: &[u8],
    src_w: u32,
    src_h: u32,
    cfg: &VisionConfig,
    proj_w: &[f32],
    proj_b: Option<&[f32]>,
) -> Result<u32, ffi::asmie_status_t> {
    let bias_ptr = match proj_b {
        Some(b) => {
            if b.len() < cfg.embed_dim as usize {
                return Err(ffi::ASMIE_ERR_INVALID_ARG);
            }
            b.as_ptr()
        }
        None => ptr::null(),
    };
    let mut out_n_patches: u32 = 0;
    let st = unsafe {
        ffi::asmie_vision_patch_embed(
            out_patches.as_mut_ptr(),
            out_patches.len(),
            rgb888.as_ptr(),
            src_w,
            src_h,
            cfg as *const VisionConfig,
            proj_w.as_ptr(),
            bias_ptr,
            &mut out_n_patches,
        )
    };
    if st == ffi::ASMIE_OK {
        Ok(out_n_patches)
    } else {
        Err(st)
    }
}

/// Cross-modal linear projection into caller buffer (zero allocation).
pub fn linear_project_f32_into(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    n_tokens: u32,
    in_dim: u32,
    out_dim: u32,
) -> Result<(), ffi::asmie_status_t> {
    let nt = n_tokens as usize;
    let id = in_dim as usize;
    let od = out_dim as usize;
    if nt == 0 || id == 0 || od == 0 || input.len() < nt * id || weight.len() < od * id || out.len() < nt * od {
        return Err(ffi::ASMIE_ERR_INVALID_ARG);
    }
    let bias_ptr = match bias {
        Some(b) => {
            if b.len() < od {
                return Err(ffi::ASMIE_ERR_INVALID_ARG);
            }
            b.as_ptr()
        }
        None => ptr::null(),
    };
    let st = unsafe {
        ffi::asmie_linear_project_f32(
            out.as_mut_ptr(),
            input.as_ptr(),
            weight.as_ptr(),
            bias_ptr,
            n_tokens,
            in_dim,
            out_dim,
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
    //! Ergonomic `std` allocating wrappers and RAII `Lora` handle.

    use super::*;
    use crate::{check_status, Error, Status};
    use core::mem::MaybeUninit;
    use std::boxed::Box;
    use std::ffi::CString;
    use std::path::Path;
    use std::vec;
    use std::vec::Vec;

    pub fn turboquant_pack_3bit(src_rotated: &[f32]) -> Result<Vec<u8>, Error> {
        let need = turboquant_packed_bytes(src_rotated.len() as u32);
        let mut dst = vec![0u8; need];
        let written = turboquant_pack_3bit_into(&mut dst, src_rotated)
            .map_err(|st| Error::new("asmie_turboquant_pack_3bit", Status::from_raw(st)))?;
        dst.truncate(written);
        Ok(dst)
    }

    pub fn turboquant_unpack_3bit(src_packed: &[u8], d: usize) -> Result<Vec<f32>, Error> {
        let mut dst = vec![0.0f32; d];
        turboquant_unpack_3bit_into(&mut dst, src_packed)
            .map_err(|st| Error::new("asmie_turboquant_unpack_3bit", Status::from_raw(st)))?;
        Ok(dst)
    }

    pub fn quantize_row_mxfp4(src: &[f32]) -> Result<Vec<u8>, Error> {
        if src.is_empty() || !src.len().is_multiple_of(ffi::ASMIE_QK_MXFP4) {
            return Err(Error::new("asmie_quantize_row_mxfp4", Status::InvalidArg));
        }
        let mut dst = vec![0u8; (src.len() / ffi::ASMIE_QK_MXFP4) * 17];
        quantize_row_mxfp4_into(&mut dst, src)
            .map_err(|st| Error::new("asmie_quantize_row_mxfp4", Status::from_raw(st)))?;
        Ok(dst)
    }

    pub fn dequantize_row_mxfp4(src_mxfp4: &[u8], n: usize) -> Result<Vec<f32>, Error> {
        let mut dst = vec![0.0f32; n];
        dequantize_row_mxfp4_into(&mut dst, src_mxfp4)
            .map_err(|st| Error::new("asmie_dequantize_row_mxfp4", Status::from_raw(st)))?;
        Ok(dst)
    }

    pub fn gemv_mxfp4_f32(w_mxfp4: &[u8], x: &[f32], m: usize) -> Result<Vec<f32>, Error> {
        let mut y = vec![0.0f32; m];
        gemv_mxfp4_f32_into(&mut y, w_mxfp4, x)
            .map_err(|st| Error::new("asmie_gemv_mxfp4_f32", Status::from_raw(st)))?;
        Ok(y)
    }

    pub fn deltanet_step_f32(
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gate: Option<&[f32]>,
        alpha: f32,
        beta: f32,
    ) -> Result<Vec<f32>, Error> {
        let mut out = vec![0.0f32; v.len()];
        deltanet_step_f32_into(&mut out, state, q, k, v, gate, alpha, beta)
            .map_err(|st| Error::new("asmie_deltanet_step_f32", Status::from_raw(st)))?;
        Ok(out)
    }

    pub fn audio_mel_spectrogram(
        pcm_f32: &[f32],
        cfg: &MelConfig,
    ) -> Result<(Vec<f32>, u32), Error> {
        let frames = audio_mel_frames(pcm_f32.len(), cfg);
        if frames == 0 || cfg.n_mels == 0 {
            return Err(Error::new("asmie_audio_mel_spectrogram", Status::InvalidArg));
        }
        let mut out = vec![0.0f32; frames as usize * cfg.n_mels as usize];
        let got = audio_mel_spectrogram_into(&mut out, pcm_f32, cfg)
            .map_err(|st| Error::new("asmie_audio_mel_spectrogram", Status::from_raw(st)))?;
        Ok((out, got))
    }

    pub fn audio_mel_spectrogram_pcm16(
        pcm16: &[i16],
        cfg: &MelConfig,
    ) -> Result<(Vec<f32>, u32), Error> {
        let frames = audio_mel_frames(pcm16.len(), cfg);
        if frames == 0 || cfg.n_mels == 0 {
            return Err(Error::new(
                "asmie_audio_mel_spectrogram_pcm16",
                Status::InvalidArg,
            ));
        }
        let mut out = vec![0.0f32; frames as usize * cfg.n_mels as usize];
        let got = audio_mel_spectrogram_pcm16_into(&mut out, pcm16, cfg).map_err(|st| {
            Error::new("asmie_audio_mel_spectrogram_pcm16", Status::from_raw(st))
        })?;
        Ok((out, got))
    }

    pub fn vision_patch_embed(
        rgb888: &[u8],
        src_w: u32,
        src_h: u32,
        cfg: &VisionConfig,
        proj_w: &[f32],
        proj_b: Option<&[f32]>,
    ) -> Result<(Vec<f32>, u32), Error> {
        if cfg.patch_size == 0
            || !cfg.width.is_multiple_of(cfg.patch_size)
            || !cfg.height.is_multiple_of(cfg.patch_size)
            || cfg.embed_dim == 0
        {
            return Err(Error::new("asmie_vision_patch_embed", Status::InvalidArg));
        }
        let n_patches = (cfg.width / cfg.patch_size) * (cfg.height / cfg.patch_size);
        let mut out = vec![0.0f32; n_patches as usize * cfg.embed_dim as usize];
        let got = vision_patch_embed_into(&mut out, rgb888, src_w, src_h, cfg, proj_w, proj_b)
            .map_err(|st| Error::new("asmie_vision_patch_embed", Status::from_raw(st)))?;
        Ok((out, got))
    }

    pub fn linear_project_f32(
        input: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        n_tokens: u32,
        in_dim: u32,
        out_dim: u32,
    ) -> Result<Vec<f32>, Error> {
        let mut out = vec![0.0f32; n_tokens as usize * out_dim as usize];
        linear_project_f32_into(&mut out, input, weight, bias, n_tokens, in_dim, out_dim)
            .map_err(|st| Error::new("asmie_linear_project_f32", Status::from_raw(st)))?;
        Ok(out)
    }

    /// Per-layer owned FP32 low-rank matrices for constructing an in-memory `Lora`.
    #[derive(Clone, Debug, Default)]
    pub struct LoraLayerMatrices {
        pub wq_a: Option<Vec<f32>>,
        pub wq_b: Option<Vec<f32>>,
        pub wk_a: Option<Vec<f32>>,
        pub wk_b: Option<Vec<f32>>,
        pub wv_a: Option<Vec<f32>>,
        pub wv_b: Option<Vec<f32>>,
        pub wo_a: Option<Vec<f32>>,
        pub wo_b: Option<Vec<f32>>,
        pub w_gate_a: Option<Vec<f32>>,
        pub w_gate_b: Option<Vec<f32>>,
        pub w_up_a: Option<Vec<f32>>,
        pub w_up_b: Option<Vec<f32>>,
        pub w_down_a: Option<Vec<f32>>,
        pub w_down_b: Option<Vec<f32>>,
    }

    /// RAII handle for a hot-swappable `.asml` LoRA adapter (`Send + Sync`).
    pub struct Lora {
        raw: Box<ffi::asmie_lora_t>,
        _layers: Option<Box<[ffi::asmie_lora_layer_t]>>,
        _weights: Vec<Box<[f32]>>,
    }

    unsafe impl Send for Lora {}
    unsafe impl Sync for Lora {}

    fn stash_weight(opt: Option<Vec<f32>>, store: &mut Vec<Box<[f32]>>) -> *const f32 {
        match opt {
            Some(v) if !v.is_empty() => {
                let boxed = v.into_boxed_slice();
                let ptr = boxed.as_ptr();
                store.push(boxed);
                ptr
            }
            _ => ptr::null(),
        }
    }

    impl Lora {
        pub fn new(
            rank: u32,
            alpha: f32,
            hidden_size: u32,
            kv_dim: u32,
            ffn_dim: u32,
            layers: Vec<LoraLayerMatrices>,
        ) -> Result<Self, Error> {
            if rank == 0 || layers.is_empty() || hidden_size == 0 {
                return Err(Error::new("Lora::new", Status::InvalidArg));
            }
            let n_layers = layers.len() as u32;
            let mut weights = Vec::new();
            let mut raw_layers = Vec::with_capacity(layers.len());
            for l in layers {
                raw_layers.push(ffi::asmie_lora_layer_t {
                    wq_a: stash_weight(l.wq_a, &mut weights),
                    wq_b: stash_weight(l.wq_b, &mut weights),
                    wk_a: stash_weight(l.wk_a, &mut weights),
                    wk_b: stash_weight(l.wk_b, &mut weights),
                    wv_a: stash_weight(l.wv_a, &mut weights),
                    wv_b: stash_weight(l.wv_b, &mut weights),
                    wo_a: stash_weight(l.wo_a, &mut weights),
                    wo_b: stash_weight(l.wo_b, &mut weights),
                    w_gate_a: stash_weight(l.w_gate_a, &mut weights),
                    w_gate_b: stash_weight(l.w_gate_b, &mut weights),
                    w_up_a: stash_weight(l.w_up_a, &mut weights),
                    w_up_b: stash_weight(l.w_up_b, &mut weights),
                    w_down_a: stash_weight(l.w_down_a, &mut weights),
                    w_down_b: stash_weight(l.w_down_b, &mut weights),
                });
            }
            let mut boxed_layers = raw_layers.into_boxed_slice();
            let mut raw = Box::new(MaybeUninit::<ffi::asmie_lora_t>::zeroed());
            check_status(
                unsafe {
                    ffi::asmie_lora_init(
                        raw.as_mut_ptr(),
                        n_layers,
                        rank,
                        alpha,
                        hidden_size,
                        kv_dim,
                        ffn_dim,
                        boxed_layers.as_mut_ptr(),
                    )
                },
                "asmie_lora_init",
            )?;
            let raw_init = unsafe { Box::from_raw(Box::into_raw(raw) as *mut ffi::asmie_lora_t) };
            Ok(Self {
                raw: raw_init,
                _layers: Some(boxed_layers),
                _weights: weights,
            })
        }

        pub fn load_file<P: AsRef<Path>>(
            path: P,
            expected_sha256: Option<&[u8; 32]>,
        ) -> Result<Self, Error> {
            let s = path
                .as_ref()
                .to_str()
                .ok_or_else(|| Error::new("Lora::load_file", Status::InvalidArg))?;
            let c_path =
                CString::new(s).map_err(|_| Error::new("Lora::load_file", Status::InvalidArg))?;
            let sha_ptr = expected_sha256.map_or(ptr::null(), |d| d.as_ptr());
            let mut raw = Box::new(MaybeUninit::<ffi::asmie_lora_t>::zeroed());
            check_status(
                unsafe { ffi::asmie_lora_load_file(raw.as_mut_ptr(), c_path.as_ptr(), sha_ptr) },
                "asmie_lora_load_file",
            )?;
            let raw_init = unsafe { Box::from_raw(Box::into_raw(raw) as *mut ffi::asmie_lora_t) };
            Ok(Self {
                raw: raw_init,
                _layers: None,
                _weights: Vec::new(),
            })
        }

        pub fn export_file<P: AsRef<Path>>(&self, path: P, flags: u32) -> Result<(), Error> {
            let s = path
                .as_ref()
                .to_str()
                .ok_or_else(|| Error::new("Lora::export_file", Status::InvalidArg))?;
            let c_path =
                CString::new(s).map_err(|_| Error::new("Lora::export_file", Status::InvalidArg))?;
            check_status(
                unsafe { ffi::asmie_lora_export_file(self.raw.as_ref(), c_path.as_ptr(), flags) },
                "asmie_lora_export_file",
            )
        }

        pub fn rank(&self) -> u32 {
            self.raw.rank
        }

        pub fn alpha(&self) -> f32 {
            self.raw.alpha
        }

        pub fn scale(&self) -> f32 {
            self.raw.scale
        }

        pub fn n_layers(&self) -> u32 {
            self.raw.n_layers
        }

        pub fn sha256(&self) -> [u8; 32] {
            self.raw.sha256
        }

        pub(crate) fn as_raw(&self) -> *const ffi::asmie_lora_t {
            self.raw.as_ref() as *const ffi::asmie_lora_t
        }
    }

    impl Drop for Lora {
        fn drop(&mut self) {
            unsafe {
                ffi::asmie_lora_free(self.raw.as_mut());
            }
        }
    }
}
