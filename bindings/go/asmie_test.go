package asmie

import (
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sync"
	"testing"
)

func genTestModels(t *testing.T) string {
	t.Helper()
	tmpDir := t.TempDir()
	modelsDir := filepath.Join(tmpDir, "models")
	if err := os.MkdirAll(modelsDir, 0o755); err != nil {
		t.Fatalf("mkdir models: %v", err)
	}
	script := filepath.Join("..", "..", "tools", "gen_test_models.py")
	cmd := exec.Command("python3", script, "--out-dir", modelsDir)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("gen_test_models.py failed: %v\n%s", err, string(out))
	}
	return modelsDir
}

func TestPlatformAndCrypto(t *testing.T) {
	if v := Version(); v == "" {
		t.Fatal("Version() returned empty string")
	}
	isa := DetectISA()
	if isa&ISAPortable == 0 {
		t.Fatalf("DetectISA() missing portable bit: 0x%x", isa)
	}
	if _, err := CheckISA(ISAPortable); err != nil {
		t.Fatalf("CheckISA(ISAPortable) failed: %v", err)
	}
	// Fail-closed foreign ISA check
	foreign := ISAARM64SVE2
	if runtime.GOARCH == "arm64" {
		foreign = ISAX86AVX2
	}
	missing, err := CheckISA(foreign)
	if err == nil || missing == 0 {
		t.Fatalf("expected CheckISA(foreign) to fail closed, got missing=0x%x err=%v", missing, err)
	}
	if ISAName(ISAPortable) != "portable" {
		t.Fatalf("unexpected ISAName(ISAPortable): %q", ISAName(ISAPortable))
	}
	info := GetCPUInfo()
	if info.NumCores == 0 {
		t.Fatalf("GetCPUInfo().NumCores == 0")
	}

	// FIPS 180-4 SHA-256 test vector for "abc"
	gotHex := SHA256Hex([]byte("abc"))
	wantHex := "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
	if gotHex != wantHex {
		t.Fatalf("SHA256Hex('abc') = %s, want %s", gotHex, wantHex)
	}

	mac1 := HMACSHA256([]byte("key"), []byte("The quick brown fox jumps over the lazy dog"))
	mac2 := HMACSHA256([]byte("key"), []byte("The quick brown fox jumps over the lazy dog"))
	if !ConstantTimeEqual(mac1[:], mac2[:]) {
		t.Fatal("HMACSHA256 mismatch on identical inputs")
	}
	mac2[0] ^= 0xff
	if ConstantTimeEqual(mac1[:], mac2[:]) {
		t.Fatal("ConstantTimeEqual returned true for differing MACs")
	}

	secret := []byte("sensitive-prompt-secret-12345")
	SecureZero(secret)
	for i, b := range secret {
		if b != 0 {
			t.Fatalf("SecureZero failed at byte %d: 0x%02x", i, b)
		}
	}
}

func TestModelLoadVerifyGenerateProfileAndGrammar(t *testing.T) {
	modelsDir := genTestModels(t)
	ggufPath := filepath.Join(modelsDir, "tiny_llama.gguf")
	signedPath := filepath.Join(t.TempDir(), "signed.asmie")
	tamperedPath := filepath.Join(t.TempDir(), "tampered.asmie")

	// 1. Load GGUF & export .asmie with CRC32 + SHA-256
	ggufModel, err := LoadModelFile(ggufPath, nil)
	if err != nil {
		t.Fatalf("LoadModelFile(gguf): %v", err)
	}
	defer ggufModel.Close()

	if fm, _ := ggufModel.Format(); fm != FormatGGUF {
		t.Fatalf("expected FormatGGUF, got %v", fm)
	}
	exportFlags := FileFlagXIPReady | FileFlagHasVocab | FileFlagHasCRC32 | FileFlagHasSHA256
	if err := ggufModel.ExportASMIE(signedPath, 64, exportFlags); err != nil {
		t.Fatalf("ExportASMIE: %v", err)
	}

	// 2. Load with embedded SHA-256 verification
	m, err := LoadModelFile(signedPath, &LoadOptions{VerifyCRC: true, VerifySHA256: true})
	if err != nil {
		t.Fatalf("LoadModelFile(signed embedded): %v", err)
	}
	defer m.Close()

	shaHex, err := m.SHA256Hex()
	if err != nil || len(shaHex) != 64 {
		t.Fatalf("SHA256Hex failed: %q err=%v", shaHex, err)
	}

	// 3. Load with pinned SHA-256 hex digest
	mPinned, err := LoadModelFile(signedPath, &LoadOptions{ExpectedSHA256Hex: shaHex})
	if err != nil {
		t.Fatalf("LoadModelFile(pinned): %v", err)
	}
	mPinned.Close()

	// 4. Verify tamper detection fails closed
	rawBytes, err := os.ReadFile(signedPath)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	rawBytes[len(rawBytes)/2] ^= 0x55
	if err := os.WriteFile(tamperedPath, rawBytes, 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	if bad, err := LoadModelFile(tamperedPath, &LoadOptions{VerifySHA256: true}); err == nil {
		bad.Close()
		t.Fatal("expected tampered model to fail SHA-256 verification")
	}

	// 5. Load from memory buffer
	goodBytes, err := os.ReadFile(signedPath)
	if err != nil {
		t.Fatalf("ReadFile(good): %v", err)
	}
	mMem, err := LoadModelMemory(goodBytes, &LoadOptions{VerifySHA256: true})
	if err != nil {
		t.Fatalf("LoadModelMemory: %v", err)
	}
	defer mMem.Close()

	cfg, err := m.Config()
	if err != nil || cfg.NLayers == 0 || cfg.HiddenSize == 0 || cfg.VocabSize == 0 {
		t.Fatalf("invalid model config: %+v err=%v", cfg, err)
	}

	budget, err := m.EstimateMemory(&ContextParams{KVDtype: DtypeI8, KVSinkLen: 2, MaxSeqLen: 32})
	if err != nil || budget.TotalRAMBytes == 0 {
		t.Fatalf("EstimateMemory failed: %+v err=%v", budget, err)
	}

	// 6. Tokenize / Detokenize
	toks, err := m.Tokenize("Hi", true)
	if err != nil || len(toks) == 0 {
		t.Fatalf("Tokenize failed: %v err=%v", toks, err)
	}
	piece, err := m.Detokenize(toks[len(toks)-1])
	if err != nil || piece == "" {
		t.Fatalf("Detokenize failed: %q err=%v", piece, err)
	}

	// 7. Create Context with profiler + zeroize-on-free
	ctx, err := NewContext(m, &ContextParams{
		NThreads:      2,
		Profile:       true,
		ZeroizeOnFree: true,
	})
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	defer ctx.Close()

	if bn, err := ctx.BackendName(); err != nil || bn == "" {
		t.Fatalf("BackendName failed: %q err=%v", bn, err)
	}

	// EvalToken & EvalBatch + Embeddings (v0.3.0)
	if _, err := ctx.Embedding(); err == nil {
		t.Fatal("expected Embedding() before eval to fail with StatusState")
	}
	logits, err := ctx.EvalToken(toks[0], 0)
	if err != nil || uint32(len(logits)) != cfg.VocabSize {
		t.Fatalf("EvalToken: len=%d vocab=%d err=%v", len(logits), cfg.VocabSize, err)
	}
	emb1, err := ctx.Embedding()
	if err != nil || uint32(len(emb1)) != cfg.HiddenSize {
		t.Fatalf("Embedding after EvalToken: len=%d hidden=%d err=%v", len(emb1), cfg.HiddenSize, err)
	}
	var normSq float64
	for _, v := range emb1 {
		normSq += float64(v) * float64(v)
	}
	norm := math.Sqrt(normSq)
	if math.Abs(norm-1.0) > 1e-3 {
		t.Fatalf("expected unit L2 embedding norm, got %.6f", norm)
	}
	if err := ctx.ResetKV(); err != nil {
		t.Fatalf("ResetKV: %v", err)
	}
	logitsBatch, err := ctx.EvalBatch(toks, 0)
	if err != nil || uint32(len(logitsBatch)) != cfg.VocabSize {
		t.Fatalf("EvalBatch: len=%d err=%v", len(logitsBatch), err)
	}
	emb2, err := ctx.Embedding()
	if err != nil || uint32(len(emb2)) != cfg.HiddenSize {
		t.Fatalf("Embedding after EvalBatch: len=%d err=%v", len(emb2), err)
	}

	// GenerateText + streaming callback + deterministic replay
	var streamed string
	var cbCount int
	out1, err := ctx.GenerateText("Hi", &GenParams{
		MaxNewTokens: 10,
		Temperature:  Float32Ptr(0.0),
		Seed:         Uint64Ptr(42),
		OnToken: func(tokenID int32, piece string) bool {
			streamed += piece
			cbCount++
			return true
		},
	})
	if err != nil {
		t.Fatalf("GenerateText: %v", err)
	}
	if cbCount == 0 || streamed != out1 {
		t.Fatalf("streaming mismatch: cbCount=%d streamed=%q out1=%q", cbCount, streamed, out1)
	}

	// Profiler check
	prof, err := ctx.OpProfile()
	if err != nil {
		t.Fatalf("OpProfile: %v", err)
	}
	if prof.TokensProfiled == 0 || prof.Norm.Calls == 0 || prof.FFN.Calls == 0 {
		t.Fatalf("expected non-zero profiler stats, got %+v", prof)
	}

	// Zeroize check
	if err := ctx.Zeroize(); err != nil {
		t.Fatalf("Zeroize: %v", err)
	}

	// 8. JSON Grammar constrained decoding
	jg, err := NewJSONGrammar()
	if err != nil {
		t.Fatalf("NewJSONGrammar: %v", err)
	}
	defer jg.Close()

	jsonOut, err := ctx.GenerateText("", &GenParams{
		MaxNewTokens: 12,
		Temperature:  Float32Ptr(0.0),
		Seed:         Uint64Ptr(7),
		Grammar:      jg,
	})
	if err != nil {
		t.Fatalf("GenerateText(JSON grammar): %v", err)
	}
	if len(jsonOut) == 0 || jg.Failed() {
		t.Fatalf("JSON grammar failed: out=%q failed=%v", jsonOut, jg.Failed())
	}

	// 9. Enum Grammar constrained decoding
	eg, err := NewEnumGrammar([]string{"yes", "no"})
	if err != nil {
		t.Fatalf("NewEnumGrammar: %v", err)
	}
	defer eg.Close()

	enumOut, err := ctx.GenerateText("", &GenParams{
		MaxNewTokens: 6,
		Temperature:  Float32Ptr(0.0),
		Seed:         Uint64Ptr(11),
		Grammar:      eg,
	})
	if err != nil {
		t.Fatalf("GenerateText(Enum grammar): %v", err)
	}
	if enumOut != "yes" && enumOut != "no" {
		t.Fatalf("Enum grammar expected 'yes' or 'no', got %q", enumOut)
	}
	if !eg.Complete() || eg.Failed() {
		t.Fatalf("Enum grammar state invalid: complete=%v failed=%v", eg.Complete(), eg.Failed())
	}

	// 10. Concurrent goroutines sharing immutable Model
	const workers = 4
	results := make([]string, workers)
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			wCtx, err := NewContext(m, &ContextParams{NThreads: 1, ZeroizeOnFree: true})
			if err != nil {
				errs[idx] = err
				return
			}
			defer wCtx.Close()
			results[idx], errs[idx] = wCtx.GenerateText("Hi", &GenParams{
				MaxNewTokens: 8,
				Temperature:  Float32Ptr(0.0),
				Seed:         Uint64Ptr(42),
			})
		}(w)
	}
	wg.Wait()
	for w := 0; w < workers; w++ {
		if errs[w] != nil {
			t.Fatalf("worker %d failed: %v", w, errs[w])
		}
		if results[w] != results[0] {
			t.Fatalf("worker %d non-deterministic output: %q vs %q", w, results[w], results[0])
		}
	}
}

func TestNanoZeroFloat2KBSRAM(t *testing.T) {
	if bn := NanoBackendName(); bn == "" {
		t.Fatal("NanoBackendName() returned empty string")
	}

	blob, err := NanoBuildDemoBlob(nil, 0xA51E0300)
	if err != nil {
		t.Fatalf("NanoBuildDemoBlob: %v", err)
	}
	if len(blob) == 0 || len(blob) > 3072 {
		t.Fatalf("unexpected canonical demo blob size: %d B (expected <= 3072 B)", len(blob))
	}

	model, err := LoadNanoModel(blob)
	if err != nil {
		t.Fatalf("LoadNanoModel: %v", err)
	}
	defer model.Close()

	hdr, err := model.Header()
	if err != nil {
		t.Fatalf("Header: %v", err)
	}
	if hdr.Magic != NanoMagic || hdr.Vocab == 0 {
		t.Fatalf("unexpected nano header: %+v", hdr)
	}

	sramNeed, err := model.SRAMRequired()
	if err != nil || sramNeed == 0 || sramNeed > 2048 {
		t.Fatalf("unexpected nano SRAM budget: %d B (expected <= 2048 B), err=%v", sramNeed, err)
	}
	if NanoSRAMRequired(hdr) != sramNeed {
		t.Fatalf("NanoSRAMRequired mismatch: %d vs %d", NanoSRAMRequired(hdr), sramNeed)
	}

	ctx, err := NewNanoContext(model)
	if err != nil {
		t.Fatalf("NewNanoContext: %v", err)
	}
	defer ctx.Close()

	if ctx.SRAMBytes() != sramNeed {
		t.Fatalf("ctx.SRAMBytes() = %d, want %d", ctx.SRAMBytes(), sramNeed)
	}

	tok := uint16(1)
	rng := uint32(0x12345678)
	var firstTok uint16
	for step := 0; step < 8; step++ {
		logits, err := ctx.Forward(tok)
		if err != nil || len(logits) != int(hdr.Vocab) {
			t.Fatalf("Forward step %d: len=%d err=%v", step, len(logits), err)
		}
		if step < 4 {
			tok = NanoArgmax(logits)
		} else {
			tok = NanoSample(logits, 4, &rng)
		}
		if step == 0 {
			firstTok = tok
		}
	}
	if ctx.TokensDone() != 8 || ctx.GEMVCalls() == 0 {
		t.Fatalf("unexpected nano counters: tokens=%d gemv=%d", ctx.TokensDone(), ctx.GEMVCalls())
	}

	if err := ctx.Reset(); err != nil {
		t.Fatalf("Reset: %v", err)
	}
	again, err := ctx.ForwardArgmax(1)
	if err != nil || again != firstTok {
		t.Fatalf("ForwardArgmax determinism mismatch: got %d want %d (err=%v)", again, firstTok, err)
	}
	if err := ctx.Zeroize(); err != nil {
		t.Fatalf("Zeroize: %v", err)
	}

	// CRC32 tamper rejection
	tampered := make([]byte, len(blob))
	copy(tampered, blob)
	tampered[len(tampered)-5] ^= 0xFF
	if bad, err := LoadNanoModel(tampered); err == nil {
		bad.Close()
		t.Fatal("expected tampered ASMN blob to fail CRC32 check")
	}
}

