use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::thread;

use asmie::ffi;
use asmie::nano;
use asmie::{
    audio_mel_frames, audio_mel_spectrogram, audio_mel_spectrogram_pcm16, check_isa, cpu_info,
    ct_memeq, deltanet_step_f32, dequantize_row_mxfp4, detect_isa, frontier_backend_name,
    fwht_f32, gemv_mxfp4_f32, hmac_sha256, isa_name, linear_project_f32, quantize_row_mxfp4,
    secure_zero, sha256_hex, turboquant_dot_3bit, turboquant_pack_3bit, turboquant_packed_bytes,
    turboquant_unpack_3bit, vec_dot_mxfp4_f32, version, vision_patch_embed, AlignedSram, Context,
    ContextParams, GenParams, Grammar, LoadOptions, Lora, LoraLayerMatrices, MelConfig, Model,
    NanoContext, NanoError, NanoModel, OwnedNanoContext, OwnedNanoModel, Status, VisionConfig,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        p.push(format!("{prefix}_{pid}_{nanos}"));
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn gen_test_models(dir: &Path) -> PathBuf {
    let models = dir.join("models");
    fs::create_dir_all(&models).expect("create models dir");
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tools")
        .join("gen_test_models.py");
    let status = Command::new("python3")
        .arg(&script)
        .arg("--out-dir")
        .arg(&models)
        .status()
        .expect("invoke tools/gen_test_models.py");
    assert!(status.success(), "gen_test_models.py failed");
    models
}

#[test]
fn test_platform_isa_and_crypto() {
    assert_eq!(version(), ffi::ASMIE_VERSION_STRING);
    assert_eq!(version(), env!("CARGO_PKG_VERSION"));
    let isa = detect_isa();
    assert_ne!(isa & ffi::ASMIE_ISA_PORTABLE, 0);
    assert!(check_isa(ffi::ASMIE_ISA_PORTABLE).is_ok());

    // Fail-closed foreign ISA check
    let foreign = if cfg!(target_arch = "aarch64") {
        ffi::ASMIE_ISA_X86_AVX2
    } else {
        ffi::ASMIE_ISA_ARM64_SVE2
    };
    let (missing, err) = check_isa(foreign).expect_err("foreign ISA must fail closed");
    assert_ne!(missing, 0);
    assert_eq!(err.status, Status::Unsupported);

    assert_eq!(isa_name(ffi::ASMIE_ISA_PORTABLE), "portable");
    let info = cpu_info();
    assert!(info.num_cores >= 1);

    // FIPS 180-4 SHA-256("abc")
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    let m1 = hmac_sha256(b"key", b"The quick brown fox jumps over the lazy dog");
    let mut m2 = hmac_sha256(b"key", b"The quick brown fox jumps over the lazy dog");
    assert!(ct_memeq(&m1, &m2));
    m2[0] ^= 0xff;
    assert!(!ct_memeq(&m1, &m2));

    let mut secret = *b"rust-raii-secret-buffer-to-zero!";
    secure_zero(&mut secret);
    assert!(secret.iter().all(|&b| b == 0));
}

#[test]
fn test_model_context_grammar_embedding_profiler_and_concurrency() {
    let tmp = TempDir::new("asmie_rust_int");
    let models = gen_test_models(tmp.path());
    let gguf = models.join("tiny_llama.gguf");
    let signed = tmp.path().join("signed.asmie");
    let tampered = tmp.path().join("tampered.asmie");

    // 1. Load GGUF & export .asmie with CRC32 + trailing SHA-256
    let m_gguf = Model::load_file(&gguf, &LoadOptions::new()).expect("load GGUF");
    assert_eq!(m_gguf.format(), ffi::ASMIE_FMT_GGUF);
    let eflags = ffi::ASMIE_FILE_FLAG_XIP_READY
        | ffi::ASMIE_FILE_FLAG_HAS_VOCAB
        | ffi::ASMIE_FILE_FLAG_HAS_CRC32
        | ffi::ASMIE_FILE_FLAG_HAS_SHA256;
    m_gguf
        .export_asmie(&signed, 64, eflags)
        .expect("export .asmie");
    drop(m_gguf);

    // 2. Load signed .asmie with embedded & pinned SHA-256 verification
    let m = Arc::new(
        Model::load_file(
            &signed,
            &LoadOptions::new().verify_crc(true).verify_sha256(true),
        )
        .expect("load verified .asmie"),
    );
    let digest_hex = m.sha256_hex().expect("sha256_hex");
    assert_eq!(digest_hex.len(), 64);

    let pinned_opts = LoadOptions::new()
        .expected_sha256_hex(&digest_hex)
        .expect("parse sha256");
    let _m_pinned = Model::load_file(&signed, &pinned_opts).expect("load pinned .asmie");

    // 3. Tamper detection fails closed
    let mut bad_bytes = fs::read(&signed).expect("read signed");
    let mid = bad_bytes.len() / 2;
    bad_bytes[mid] ^= 0x55;
    fs::write(&tampered, &bad_bytes).expect("write tampered");
    let err = Model::load_file(&tampered, &LoadOptions::new().verify_sha256(true))
        .err()
        .expect("tampered model must fail");
    assert_ne!(err.status, Status::Ok);

    // 4. Load from in-memory Vec<u8>
    let good_bytes = fs::read(&signed).expect("read signed");
    let m_mem = Model::load_memory(good_bytes, &LoadOptions::new().verify_sha256(true))
        .expect("load_memory");
    assert_eq!(m_mem.config().hidden_size, m.config().hidden_size);
    drop(m_mem);

    // 5. Budget estimation & tokenization
    let budget = m
        .estimate_memory(&ContextParams::new().kv_dtype(ffi::ASMIE_DTYPE_I8).kv_sink_len(2))
        .expect("estimate_memory");
    assert!(budget.total_ram_bytes > 0);

    let toks = m.tokenize("Hi", true).expect("tokenize");
    assert!(!toks.is_empty());
    let last_piece = m.detokenize(*toks.last().unwrap()).expect("detokenize");
    assert!(!last_piece.is_empty());

    // 6. Context creation (profiler + auto-zeroize on drop)
    let mut ctx = Context::new(
        &m,
        &ContextParams::new()
            .n_threads(2)
            .profile(true)
            .zeroize_on_free(true),
    )
    .expect("create context");
    assert!(!ctx.backend_name().is_empty());

    // Before eval, embedding returns State error
    let emb_before = ctx.embedding();
    assert!(emb_before.is_err());

    // Eval token & verify L2-normalized embedding (v0.3.0)
    let logits = ctx.eval_token(toks[0], 0).expect("eval_token");
    assert_eq!(logits.len(), m.config().vocab_size as usize);

    let emb1 = ctx.embedding().expect("embedding after eval_token");
    assert_eq!(emb1.len(), m.config().hidden_size as usize);
    let norm1: f32 = emb1.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(
        (norm1 - 1.0).abs() < 1e-3,
        "expected unit L2 norm, got {norm1}"
    );

    ctx.reset_kv();
    let batch_logits = ctx.eval_batch(&toks, 0).expect("eval_batch");
    assert_eq!(batch_logits.len(), m.config().vocab_size as usize);
    let emb2 = ctx.embedding().expect("embedding after eval_batch");
    assert_eq!(emb2.len(), m.config().hidden_size as usize);

    // Streaming text generation & deterministic replay
    let mut streamed = String::new();
    let mut seen = 0usize;
    let gp = GenParams::new()
        .max_new_tokens(10)
        .temperature(0.0)
        .seed(42);
    let out = ctx
        .generate_text_stream("Hi", &gp, None, |_id, piece| {
            streamed.push_str(piece);
            seen += 1;
            true
        })
        .expect("generate_text_stream");
    assert!(seen > 0);
    assert_eq!(streamed, out);

    let prof = ctx.op_profile().expect("op_profile");
    assert!(prof.tokens_profiled > 0);
    assert!(prof.norm.calls > 0 && prof.ffn.calls > 0);

    // Zeroize clears embedding state too
    ctx.zeroize();
    assert!(ctx.embedding().is_err());

    // 7. JSON & Enum constrained grammars
    let mut jg = Grammar::json().expect("json grammar");
    let json_out = ctx
        .generate_text(
            "",
            &GenParams::new().max_new_tokens(12).temperature(0.0).seed(7),
            Some(&mut jg),
        )
        .expect("json grammar gen");
    assert!(!json_out.is_empty());
    assert!(!jg.is_failed());

    let mut eg = Grammar::enumeration(&["yes", "no"]).expect("enum grammar");
    let enum_out = ctx
        .generate_text(
            "",
            &GenParams::new().max_new_tokens(6).temperature(0.0).seed(11),
            Some(&mut eg),
        )
        .expect("enum grammar gen");
    assert!(enum_out == "yes" || enum_out == "no", "got {enum_out:?}");
    assert!(eg.is_complete() && !eg.is_failed());

    // Explicitly drop ctx (triggers automatic Drop zeroize + destroy)
    drop(ctx);

    // 8. Multi-threaded concurrent contexts sharing one Arc<Model>
    let mut handles = Vec::new();
    for _ in 0..4 {
        let model_ref = Arc::clone(&m);
        handles.push(thread::spawn(move || {
            let mut c = Context::new(&model_ref, &ContextParams::new().n_threads(1))
                .expect("worker ctx");
            c.generate_text(
                "Hi",
                &GenParams::new().max_new_tokens(8).temperature(0.0).seed(42),
                None,
            )
            .expect("worker gen")
        }));
    }
    let outs: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for o in &outs[1..] {
        assert_eq!(o, &outs[0]);
    }
}

#[test]
fn test_nano_zero_float_2kb_sram_and_drop_zeroization() {
    assert!(!nano::backend_name().is_empty());

    // 1. Canonical <3 KB Flash / <2 KB SRAM demo blob in stack-only no_std path
    let blob_sz = nano::demo_blob_size(None);
    assert!(blob_sz > 0 && blob_sz <= 3072, "blob_sz={blob_sz}");

    let mut flash_blob = [0u8; 3072];
    let written = nano::build_demo_blob(&mut flash_blob, None, 0xA51E_0300)
        .expect("build_demo_blob");
    assert_eq!(written, blob_sz);

    let model = NanoModel::from_bytes(&flash_blob[..written]).expect("NanoModel::from_bytes");
    let sram_need = model.sram_required();
    assert!(sram_need > 0 && sram_need <= 2048, "sram_need={sram_need}");

    // 2. Borrowed static 4-byte-aligned 2 KB SRAM buffer + Drop auto-zeroization verification!
    let mut sram = AlignedSram::<2048>::filled(0xAA);
    let mut tok = 1u16;
    let mut rng = 0x1234_5678u32;
    let mut seq = Vec::new();
    {
        let mut ctx = NanoContext::new(&model, &mut sram.as_mut_slice()[..sram_need])
            .expect("NanoContext::new");
        let mut logits = vec![0i32; model.vocab_size()];
        for step in 0..8 {
            ctx.forward(tok, &mut logits).expect("nano forward");
            tok = if step < 4 {
                nano::argmax(&logits)
            } else {
                nano::sample(&logits, 4, &mut rng)
            };
            seq.push(tok);
        }
        assert_eq!(ctx.tokens_done(), 8);
        assert!(ctx.gemv_calls() > 0);
        // Also test zero-buffer forward_argmax
        ctx.reset();
        let first_again = ctx.forward_argmax(1).expect("forward_argmax");
        assert_eq!(first_again, seq[0]);
        // ctx drops here -> MUST automatically zeroize sram[..sram_need]!
    }
    assert!(
        sram.as_slice()[..sram_need].iter().all(|&b| b == 0),
        "NanoContext Drop must zeroize entire SRAM buffer"
    );

    // 3. Tamper detection on CRC32
    let mut bad_blob = flash_blob[..written].to_vec();
    let idx = bad_blob.len() - 5;
    bad_blob[idx] ^= 0xFF;
    let err = NanoModel::from_bytes(&bad_blob)
        .err()
        .expect("tampered ASMN blob must fail CRC32");
    assert_eq!(err, NanoError::Corrupt);

    // 4. Owned std convenience wrappers
    let owned_model = OwnedNanoModel::demo(None, 0xA51E_0300).expect("OwnedNanoModel::demo");
    assert!(owned_model.blob_bytes() <= 3072);
    assert!(owned_model.sram_required() <= 2048);
    let mut owned_ctx = OwnedNanoContext::new(&owned_model).expect("OwnedNanoContext::new");
    let first_owned = owned_ctx.forward_argmax(1).expect("owned forward_argmax");
    assert_eq!(first_owned, seq[0]);
}

#[test]
fn test_frontier_primitives_and_multimodal() {
    assert!(!frontier_backend_name().is_empty());

    // 1. FWHT orthonormal involution
    let d = 128usize;
    let orig: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.37 + 0.1).sin()).collect();
    let mut rot = orig.clone();
    fwht_f32(&mut rot, 0xA51E_0400).expect("fwht forward");
    let mut inv = rot.clone();
    fwht_f32(&mut inv, 0xA51E_0400).expect("fwht inverse");
    for (a, b) in inv.iter().zip(orig.iter()) {
        assert!((a - b).abs() < 1e-4, "fwht involution diff: {a} vs {b}");
    }

    // 2. TurboQuant 3-bit packing (>10x compression vs FP32) + dot + unpack
    assert_eq!(turboquant_packed_bytes(d as u32), 50);
    let packed = turboquant_pack_3bit(&rot).expect("turboquant_pack_3bit");
    assert_eq!(packed.len(), 50);
    let unpacked = turboquant_unpack_3bit(&packed, d).expect("turboquant_unpack_3bit");
    let dot_tq = turboquant_dot_3bit(&rot, &packed);
    let dot_unpack: f32 = rot.iter().zip(unpacked.iter()).map(|(a, b)| a * b).sum();
    assert!(
        (dot_tq - dot_unpack).abs() < 1e-3,
        "turboquant dot diff: {dot_tq} vs {dot_unpack}"
    );

    // 3. OCP MXFP4 quantize / dequantize / vec_dot / gemv
    let m = 8usize;
    let k = 64usize;
    let w_f32: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.19).cos() * 2.5).collect();
    let x_f32: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.23).sin()).collect();
    let row_bytes = (k / 32) * 17;
    let mut w_mx = Vec::with_capacity(m * row_bytes);
    let mut w_deq = Vec::with_capacity(m * k);
    for r in 0..m {
        let qb = quantize_row_mxfp4(&w_f32[r * k..(r + 1) * k]).expect("quantize_row_mxfp4");
        let dq = dequantize_row_mxfp4(&qb, k).expect("dequantize_row_mxfp4");
        w_mx.extend_from_slice(&qb);
        w_deq.extend_from_slice(&dq);
    }
    let dot0 = vec_dot_mxfp4_f32(&w_mx[..row_bytes], &x_f32);
    let ref0: f32 = w_deq[..k].iter().zip(x_f32.iter()).map(|(a, b)| a * b).sum();
    assert!((dot0 - ref0).abs() < 1e-3, "mxfp4 dot diff: {dot0} vs {ref0}");
    let y_mx = gemv_mxfp4_f32(&w_mx, &x_f32, m).expect("gemv_mxfp4_f32");
    assert_eq!(y_mx.len(), m);
    assert!((y_mx[0] - dot0).abs() < 1e-4);

    // 4. Gated DeltaNet recurrent step
    let d_k = 16usize;
    let d_v = 16usize;
    let mut state = vec![0.0f32; d_k * d_v];
    let q = vec![0.25f32; d_k];
    let kv = vec![0.5f32; d_k];
    let vv = vec![1.0f32; d_v];
    let gate = vec![1.5f32; d_v];
    let dn_out =
        deltanet_step_f32(&mut state, &q, &kv, &vv, Some(&gate), 0.9, 0.5).expect("deltanet");
    assert_eq!(dn_out.len(), d_v);
    assert!(dn_out.iter().all(|v| v.is_finite() && *v > 0.0));

    // 5. Multimodal Audio Mel (F32 + PCM16) + Vision Patch Embed + Linear Projector
    let mel_cfg = MelConfig {
        sample_rate: 16000,
        n_fft: 256,
        hop_length: 160,
        n_mels: 40,
        f_min: 0.0,
        f_max: 0.0,
    };
    let n_samples = 1600usize;
    let exp_frames = audio_mel_frames(n_samples, &mel_cfg);
    assert!(exp_frames > 0);
    let pcm16: Vec<i16> = (0..n_samples)
        .map(|i| {
            let s = 0.5 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16000.0).sin();
            (s * 32767.0) as i16
        })
        .collect();
    let pcm_f32: Vec<f32> = pcm16.iter().map(|&s| (s as f32) / 32768.0).collect();
    let (mel1, f1) = audio_mel_spectrogram(&pcm_f32, &mel_cfg).expect("mel f32");
    let (mel2, f2) = audio_mel_spectrogram_pcm16(&pcm16, &mel_cfg).expect("mel pcm16");
    assert_eq!(f1, exp_frames);
    assert_eq!(f2, exp_frames);
    for (a, b) in mel1.iter().zip(mel2.iter()) {
        assert!((a - b).abs() < 1e-5, "mel f32 vs pcm16 diff: {a} vs {b}");
    }

    let vis_cfg = VisionConfig {
        width: 16,
        height: 16,
        patch_size: 8,
        embed_dim: 16,
        mean: [0.5, 0.5, 0.5],
        std: [0.5, 0.5, 0.5],
    };
    let rgb: Vec<u8> = (0..24 * 24 * 3).map(|i| ((i * 37) & 0xff) as u8).collect();
    let proj_w = vec![0.01f32; 16 * (8 * 8 * 3)];
    let (patches, n_patches) =
        vision_patch_embed(&rgb, 24, 24, &vis_cfg, &proj_w, None).expect("vision_patch_embed");
    assert_eq!(n_patches, 4);
    assert_eq!(patches.len(), 64);

    let x_w = vec![0.05f32; 8 * 16];
    let x_b = vec![0.1f32; 8];
    let projected =
        linear_project_f32(&patches, &x_w, Some(&x_b), n_patches, 16, 8).expect("linear_project");
    assert_eq!(projected.len(), 32);
    assert!(projected.iter().all(|v| v.is_finite()));
}

#[test]
fn test_frontier_runtime_lora_prefix_spec_ngram_and_eval_embedding() {
    let tmp = TempDir::new("asmie_rust_v04");
    let models = gen_test_models(tmp.path());
    let model_path = models.join("tiny_llama_f32.asmie");

    let m = Model::load_file(&model_path, &LoadOptions::new()).expect("load f32 model");
    let cfg = *m.config();
    let mut ctx = Context::new(&m, &ContextParams::new().n_threads(1)).expect("create ctx");

    // 1. Hot-swappable LoRA (.asml export/load/SHA-256 verify/scoped with_lora)
    let rank = 4u32;
    let kv_dim = if cfg.n_kv_heads * cfg.head_dim > 0 {
        cfg.n_kv_heads * cfg.head_dim
    } else {
        cfg.hidden_size
    };
    let mut layers = Vec::with_capacity(cfg.n_layers as usize);
    for l in 0..cfg.n_layers {
        let a: Vec<f32> = (0..(rank * cfg.hidden_size) as usize)
            .map(|i| 0.05 * ((i % 7) as f32 - 3.0))
            .collect();
        let b: Vec<f32> = (0..(cfg.hidden_size * rank) as usize)
            .map(|i| 0.05 * (((i + l as usize) % 5) as f32 - 2.0))
            .collect();
        layers.push(LoraLayerMatrices {
            wq_a: Some(a.clone()),
            wq_b: Some(b.clone()),
            wo_a: Some(a),
            wo_b: Some(b),
            ..Default::default()
        });
    }
    let lora = Lora::new(
        rank,
        8.0,
        cfg.hidden_size,
        kv_dim,
        cfg.intermediate_size,
        layers,
    )
    .expect("Lora::new");
    let lora_path = tmp.path().join("adapter.asml");
    lora.export_file(&lora_path, ffi::ASMIE_LORA_FLAG_HAS_SHA256)
        .expect("Lora::export_file");
    let loaded = Lora::load_file(&lora_path, None).expect("Lora::load_file");
    assert_eq!(loaded.rank(), rank);
    let digest = loaded.sha256();
    let _verified = Lora::load_file(&lora_path, Some(&digest)).expect("Lora::load_file pinned");

    let toks = m.tokenize("Hi", true).expect("tokenize");
    let base_logits = ctx.eval_token(toks[0], 0).expect("eval base");
    ctx.reset_kv();
    let lora_logits = ctx
        .with_lora(&loaded, |c| c.eval_token(toks[0], 0).expect("eval lora"))
        .expect("with_lora");
    let max_diff = base_logits
        .iter()
        .zip(lora_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff > 1e-6, "LoRA must alter logits, max_diff={max_diff}");

    // 2. Radix Prefix Save / Restore bit-exact replay + CRC32 tamper rejection
    ctx.reset_kv();
    let _ = ctx.eval_batch(&toks, 0).expect("eval_batch");
    let snap = ctx.prefix_save().expect("prefix_save");
    assert!(!snap.is_empty());
    let next_ref = ctx
        .eval_token(*toks.last().unwrap(), toks.len() as u32)
        .expect("eval next ref");

    ctx.reset_kv();
    ctx.prefix_restore(&snap).expect("prefix_restore");
    let next_restored = ctx
        .eval_token(*toks.last().unwrap(), toks.len() as u32)
        .expect("eval next restored");
    assert_eq!(next_ref, next_restored);

    let mut bad_snap = snap.clone();
    let last_idx = bad_snap.len() - 1;
    bad_snap[last_idx] ^= 0xFF;
    assert!(ctx.prefix_restore(&bad_snap).is_err());

    // 3. Training-free N-gram speculative decoding exact greedy parity
    let prompt_toks = m.tokenize("Hi Hi Hi", true).expect("tokenize ngram");
    ctx.reset_kv();
    let ref_text = ctx
        .generate_text(
            "Hi Hi Hi",
            &GenParams::new().max_new_tokens(10).temperature(0.0).seed(42),
            None,
        )
        .expect("ref gen");
    ctx.reset_kv();
    let (spec_text, stats) = ctx
        .generate_speculative_ngram(
            &prompt_toks,
            10,
            2,
            4,
            &GenParams::new().temperature(0.0).seed(42),
            |_, _| true,
        )
        .expect("speculative ngram");
    assert_eq!(spec_text, ref_text);
    assert!(stats.total_generated > 0 && stats.verify_steps > 0);

    // 4. Multimodal eval_embedding + TurboQuant 3-bit KV context
    let mut tq_ctx = Context::new(&m, &ContextParams::new().n_threads(1).turboquant_kv(true))
        .expect("create TurboQuant KV ctx");
    let emb_vec: Vec<f32> = (0..cfg.hidden_size as usize)
        .map(|i| 0.1 * ((i % 5) as f32 - 2.0))
        .collect();
    let emb_logits = tq_ctx.eval_embedding(&emb_vec, 0).expect("eval_embedding");
    assert_eq!(emb_logits.len(), cfg.vocab_size as usize);
}

#[test]
fn test_v5_accel_apis() {
    assert!(!asmie::accel_backend_name().is_empty());
    assert_eq!(asmie::turboquant_packed_bytes_nbits(128, 2, 0), 34);
    assert_eq!(asmie::turboquant_packed_bytes_nbits(128, 3, 0), 50);
    assert_eq!(asmie::turboquant_packed_bytes_nbits(128, 4, 0), 66);
    assert_eq!(
        asmie::turboquant_packed_bytes_nbits(128, 3, ffi::ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL),
        68
    );
    assert_eq!(
        asmie::repack_bytes_required(ffi::ASMIE_DTYPE_Q4_0, 8, 256, ffi::ASMIE_REPACK_Q4_0_R8),
        1152
    );

    let tmp = TempDir::new("asmie_rust_v05");
    let models = gen_test_models(tmp.path());
    let model_path = models.join("tiny_llama_f32.asmie");
    let m = Model::load_file(&model_path, &LoadOptions::new()).expect("load f32 model");

    let tidx = asmie::TokIndex::new(&m).expect("TokIndex::new");
    let ids = tidx.tokenize("Hi", true).expect("TokIndex::tokenize");
    assert!(!ids.is_empty());
    let decoded = tidx.detokenize_batch(&ids[1..]).expect("detokenize_batch");
    assert!(!decoded.is_empty());

    let gcache = asmie::GrammarCache::json(&m).expect("GrammarCache::json");
    let mut rcache = asmie::RadixCache::new(None).expect("RadixCache::new");

    let mut ctx = Context::new(&m, &ContextParams::new().n_threads(1)).expect("Context::new");
    ctx.set_tok_index(Some(&tidx)).expect("set_tok_index");
    ctx.set_grammar_cache(Some(&gcache)).expect("set_grammar_cache");
    let akv = asmie::adaptive_kv_cfg_default();
    ctx.set_adaptive_kv(Some(&akv)).expect("set_adaptive_kv");
    let mut sext = asmie::sampler_ext_default();
    sext.flags = ffi::ASMIE_SAMPLER_EXT_FLAG_TOP_NSIGMA | ffi::ASMIE_SAMPLER_EXT_FLAG_DRY;
    sext.top_nsigma = 2.0;
    sext.dry_multiplier = 0.5;
    ctx.set_sampler_ext(Some(&sext)).expect("set_sampler_ext");

    let _ = ctx.eval_batch(&ids, 0).expect("eval_batch");
    rcache.insert(&ctx, &ids).expect("radix insert");
    let stats = rcache.stats().expect("radix stats");
    assert_eq!(stats.struct_size as usize, core::mem::size_of::<asmie::RadixStats>());

    ctx.reset_kv();
    let tcfg = asmie::spec_tree_cfg_default();
    let (_out, sstat) = ctx
        .generate_speculative_tree(
            &ids,
            6,
            Some(&tcfg),
            &GenParams::new().temperature(0.0).seed(42),
            |_, _| true,
        )
        .expect("generate_speculative_tree");
    assert!(sstat.total_generated > 0);

    ctx.set_tok_index(None).expect("detach tok_index");
    ctx.set_grammar_cache(None).expect("detach grammar_cache");
    ctx.set_adaptive_kv(None).expect("detach adaptive_kv");
    ctx.set_sampler_ext(None).expect("detach sampler_ext");
}
