use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::thread;

use asmie::ffi;
use asmie::nano;
use asmie::{
    check_isa, cpu_info, ct_memeq, detect_isa, hmac_sha256, isa_name, secure_zero, sha256_hex,
    version, AlignedSram, Context, ContextParams, GenParams, Grammar, LoadOptions, Model,
    NanoContext, NanoError, NanoModel, OwnedNanoContext, OwnedNanoModel, Status,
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
    assert_eq!(version(), "0.3.0");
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
