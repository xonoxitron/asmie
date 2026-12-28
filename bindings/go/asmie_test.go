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


func TestFrontierPrimitivesAndMultimodal(t *testing.T) {
	if bn := FrontierBackendName(); bn == "" {
		t.Fatal("FrontierBackendName() returned empty string")
	}

	// 1. FWHT orthonormal involution
	const d = 128
	orig := make([]float32, d)
	rot := make([]float32, d)
	for i := 0; i < d; i++ {
		orig[i] = float32(math.Sin(float64(i)*0.37 + 0.1))
		rot[i] = orig[i]
	}
	if err := FWHTF32(rot, 0xA51E0400); err != nil {
		t.Fatalf("FWHTF32 forward: %v", err)
	}
	inv := make([]float32, d)
	copy(inv, rot)
	if err := FWHTF32(inv, 0xA51E0400); err != nil {
		t.Fatalf("FWHTF32 inverse: %v", err)
	}
	for i := 0; i < d; i++ {
		if math.Abs(float64(inv[i]-orig[i])) > 1e-4 {
			t.Fatalf("FWHT involution mismatch at %d: got %.6f want %.6f", i, inv[i], orig[i])
		}
	}

	// 2. TurboQuant 3-bit packing (>10x compression) + dot + unpack
	if got := TurboQuantPackedBytes(d); got != 50 {
		t.Fatalf("TurboQuantPackedBytes(128) = %d, want 50", got)
	}
	packed, err := TurboQuantPack3Bit(rot)
	if err != nil || len(packed) != 50 {
		t.Fatalf("TurboQuantPack3Bit: len=%d err=%v", len(packed), err)
	}
	unpacked, err := TurboQuantUnpack3Bit(packed, d)
	if err != nil || len(unpacked) != d {
		t.Fatalf("TurboQuantUnpack3Bit: len=%d err=%v", len(unpacked), err)
	}
	dotTq := TurboQuantDot3Bit(rot, packed)
	var dotUnpack float32
	for i := 0; i < d; i++ {
		dotUnpack += rot[i] * unpacked[i]
	}
	if math.Abs(float64(dotTq-dotUnpack)) > 1e-3 {
		t.Fatalf("TurboQuantDot3Bit mismatch vs unpack: %.5f vs %.5f", dotTq, dotUnpack)
	}

	// 3. OCP MXFP4 quantize / dequantize / vecDot / GEMV
	const m, k = 8, 64
	wF32 := make([]float32, m*k)
	xF32 := make([]float32, k)
	for i := range wF32 {
		wF32[i] = float32(math.Cos(float64(i)*0.19)) * 2.5
	}
	for i := range xF32 {
		xF32[i] = float32(math.Sin(float64(i)*0.23))
	}
	rowBytes := (k / 32) * 17
	wMx := make([]byte, m*rowBytes)
	wDeq := make([]float32, m*k)
	for r := 0; r < m; r++ {
		qb, err := QuantizeRowMXFP4(wF32[r*k : (r+1)*k])
		if err != nil {
			t.Fatalf("QuantizeRowMXFP4: %v", err)
		}
		copy(wMx[r*rowBytes:], qb)
		dq, err := DequantizeRowMXFP4(qb, k)
		if err != nil {
			t.Fatalf("DequantizeRowMXFP4: %v", err)
		}
		copy(wDeq[r*k:], dq)
	}
	dot0, err := VecDotMXFP4F32(wMx[:rowBytes], xF32)
	if err != nil {
		t.Fatalf("VecDotMXFP4F32: %v", err)
	}
	var ref0 float32
	for c := 0; c < k; c++ {
		ref0 += wDeq[c] * xF32[c]
	}
	if math.Abs(float64(dot0-ref0)) > 1e-3 {
		t.Fatalf("VecDotMXFP4F32 mismatch: %.5f vs %.5f", dot0, ref0)
	}
	yMx, err := GEMVMXFP4F32(wMx, xF32, m, k)
	if err != nil || len(yMx) != m {
		t.Fatalf("GEMVMXFP4F32: len=%d err=%v", len(yMx), err)
	}
	if math.Abs(float64(yMx[0]-dot0)) > 1e-4 {
		t.Fatalf("GEMVMXFP4F32 row 0 mismatch: %.5f vs %.5f", yMx[0], dot0)
	}

	// 4. Gated DeltaNet recurrent step
	const dK, dV = 16, 16
	state := make([]float32, dK*dV)
	q := make([]float32, dK)
	kv := make([]float32, dK)
	vv := make([]float32, dV)
	gate := make([]float32, dV)
	for i := 0; i < dK; i++ {
		q[i] = 0.25
		kv[i] = 0.5
		vv[i] = 1.0
		gate[i] = 1.5
	}
	dnOut, err := DeltaNetStepF32(state, q, kv, vv, gate, 0.9, 0.5, dK, dV)
	if err != nil || len(dnOut) != dV {
		t.Fatalf("DeltaNetStepF32: len=%d err=%v", len(dnOut), err)
	}
	if dnOut[0] <= 0 || math.IsNaN(float64(dnOut[0])) {
		t.Fatalf("unexpected DeltaNetStepF32 output: %v", dnOut[0])
	}

	// 5. Multimodal Audio Mel (F32 & PCM16) + Vision Patch Embed + Projector
	melCfg := MelConfig{SampleRate: 16000, NFft: 256, HopLength: 160, NMels: 40}
	const nSamples = 1600
	expFrames := AudioMelFrames(nSamples, melCfg)
	if expFrames == 0 {
		t.Fatal("AudioMelFrames returned 0")
	}
	pcmF32 := make([]float32, nSamples)
	pcm16 := make([]int16, nSamples)
	for i := 0; i < nSamples; i++ {
		s := 0.5 * math.Sin(2.0*math.Pi*440.0*float64(i)/16000.0)
		pcm16[i] = int16(s * 32767.0)
		pcmF32[i] = float32(pcm16[i]) / 32768.0
	}
	mel1, f1, err := AudioMelSpectrogram(pcmF32, melCfg)
	if err != nil || f1 != expFrames || len(mel1) != int(expFrames*melCfg.NMels) {
		t.Fatalf("AudioMelSpectrogram: f=%d len=%d err=%v", f1, len(mel1), err)
	}
	mel2, f2, err := AudioMelSpectrogramPCM16(pcm16, melCfg)
	if err != nil || f2 != expFrames {
		t.Fatalf("AudioMelSpectrogramPCM16: f=%d err=%v", f2, err)
	}
	for i := range mel1 {
		if math.Abs(float64(mel1[i]-mel2[i])) > 1e-5 {
			t.Fatalf("Mel F32 vs PCM16 mismatch at %d: %.5f vs %.5f", i, mel1[i], mel2[i])
		}
	}

	visCfg := VisionConfig{
		Width: 16, Height: 16, PatchSize: 8, EmbedDim: 16,
		Mean: [3]float32{0.5, 0.5, 0.5},
		Std:  [3]float32{0.5, 0.5, 0.5},
	}
	rgb := make([]byte, 24*24*3)
	for i := range rgb {
		rgb[i] = byte((i * 37) & 0xff)
	}
	projW := make([]float32, 16*(8*8*3))
	for i := range projW {
		projW[i] = 0.01
	}
	patches, nPatches, err := VisionPatchEmbed(rgb, 24, 24, visCfg, projW, nil)
	if err != nil || nPatches != 4 || len(patches) != 64 {
		t.Fatalf("VisionPatchEmbed: patches=%d len=%d err=%v", nPatches, len(patches), err)
	}

	xW := make([]float32, 8*16)
	for i := range xW {
		xW[i] = 0.05
	}
	xB := make([]float32, 8)
	projected, err := LinearProjectF32(patches, xW, xB, nPatches, 16, 8)
	if err != nil || len(projected) != 32 {
		t.Fatalf("LinearProjectF32: len=%d err=%v", len(projected), err)
	}
}

func TestFrontierRuntimeLoraPrefixSpecNgramAndEvalEmbedding(t *testing.T) {
	modelsDir := genTestModels(t)
	modelPath := filepath.Join(modelsDir, "tiny_llama_f32.asmie")

	m, err := LoadModelFile(modelPath, nil)
	if err != nil {
		t.Fatalf("LoadModelFile: %v", err)
	}
	defer m.Close()

	cfg, err := m.Config()
	if err != nil {
		t.Fatalf("Config: %v", err)
	}

	ctx, err := NewContext(m, &ContextParams{NThreads: 1, ZeroizeOnFree: true})
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	defer ctx.Close()

	// 1. Hot-swappable LoRA (.asml export/load/SHA-256 verify/attach/detach)
	const rank = uint32(4)
	kvDim := cfg.NKVHeads * cfg.HeadDim
	if kvDim == 0 {
		kvDim = cfg.HiddenSize
	}
	layers := make([]LoraLayerMatrices, int(cfg.NLayers))
	for l := range layers {
		a := make([]float32, int(rank*cfg.HiddenSize))
		b := make([]float32, int(cfg.HiddenSize*rank))
		for i := range a {
			a[i] = 0.05 * float32((i%7)-3)
		}
		for i := range b {
			b[i] = 0.05 * float32(((i+l)%5)-2)
		}
		layers[l].WqA = a
		layers[l].WqB = b
		layers[l].WoA = a
		layers[l].WoB = b
	}
	lora, err := NewLora(rank, 8.0, cfg.HiddenSize, kvDim, cfg.IntermediateSize, layers)
	if err != nil {
		t.Fatalf("NewLora: %v", err)
	}
	defer lora.Close()

	loraPath := filepath.Join(t.TempDir(), "adapter.asml")
	if err := lora.ExportFile(loraPath, LoraFlagHasSHA256); err != nil {
		t.Fatalf("Lora.ExportFile: %v", err)
	}
	loadedLora, err := LoadLoraFile(loraPath, nil)
	if err != nil {
		t.Fatalf("LoadLoraFile: %v", err)
	}
	defer loadedLora.Close()
	if loadedLora.Rank() != rank {
		t.Fatalf("loaded LoRA rank = %d, want %d", loadedLora.Rank(), rank)
	}
	sha := loadedLora.SHA256()
	verifiedLora, err := LoadLoraFile(loraPath, &sha)
	if err != nil {
		t.Fatalf("LoadLoraFile(pinned SHA-256): %v", err)
	}
	verifiedLora.Close()

	toks, err := m.Tokenize("Hi", true)
	if err != nil {
		t.Fatalf("Tokenize: %v", err)
	}
	baseLogits, err := ctx.EvalToken(toks[0], 0)
	if err != nil {
		t.Fatalf("EvalToken(base): %v", err)
	}
	if err := ctx.ResetKV(); err != nil {
		t.Fatalf("ResetKV: %v", err)
	}
	if err := ctx.AttachLora(loadedLora); err != nil {
		t.Fatalf("AttachLora: %v", err)
	}
	loraLogits, err := ctx.EvalToken(toks[0], 0)
	if err != nil {
		t.Fatalf("EvalToken(lora): %v", err)
	}
	var maxDiff float64
	for i := range baseLogits {
		d := math.Abs(float64(baseLogits[i] - loraLogits[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff < 1e-6 {
		t.Fatalf("expected LoRA adapter to modify logits, maxDiff=%.9f", maxDiff)
	}
	if err := ctx.DetachLora(); err != nil {
		t.Fatalf("DetachLora: %v", err)
	}

	// 2. Radix Prefix Save / Restore bit-exact replay + CRC32 tamper check
	if err := ctx.ResetKV(); err != nil {
		t.Fatalf("ResetKV: %v", err)
	}
	if _, err := ctx.EvalBatch(toks, 0); err != nil {
		t.Fatalf("EvalBatch: %v", err)
	}
	snap, err := ctx.PrefixSave()
	if err != nil || len(snap) == 0 {
		t.Fatalf("PrefixSave: len=%d err=%v", len(snap), err)
	}
	nextRef, err := ctx.EvalToken(toks[len(toks)-1], uint32(len(toks)))
	if err != nil {
		t.Fatalf("EvalToken(ref): %v", err)
	}
	if err := ctx.ResetKV(); err != nil {
		t.Fatalf("ResetKV: %v", err)
	}
	if err := ctx.PrefixRestore(snap); err != nil {
		t.Fatalf("PrefixRestore: %v", err)
	}
	nextRestored, err := ctx.EvalToken(toks[len(toks)-1], uint32(len(toks)))
	if err != nil {
		t.Fatalf("EvalToken(restored): %v", err)
	}
	for i := range nextRef {
		if nextRef[i] != nextRestored[i] {
			t.Fatalf("PrefixRestore logit mismatch at %d: %.7f vs %.7f", i, nextRef[i], nextRestored[i])
		}
	}
	badSnap := append([]byte(nil), snap...)
	badSnap[len(badSnap)-1] ^= 0xFF
	if err := ctx.PrefixRestore(badSnap); err == nil {
		t.Fatal("expected tampered ASPX snapshot to fail CRC32 check")
	}

	// 3. Training-free N-gram speculative decoding lossless greedy parity
	promptToks, err := m.Tokenize("Hi Hi Hi", true)
	if err != nil {
		t.Fatalf("Tokenize(ngram): %v", err)
	}
	if err := ctx.ResetKV(); err != nil {
		t.Fatalf("ResetKV: %v", err)
	}
	refText, err := ctx.GenerateText("Hi Hi Hi", &GenParams{
		MaxNewTokens: 10,
		Temperature:  Float32Ptr(0.0),
		Seed:         Uint64Ptr(42),
	})
	if err != nil {
		t.Fatalf("GenerateText(ref): %v", err)
	}
	if err := ctx.ResetKV(); err != nil {
		t.Fatalf("ResetKV: %v", err)
	}
	specText, stats, err := ctx.GenerateSpeculativeNgram(promptToks, 10, 2, 4, &GenParams{
		Temperature: Float32Ptr(0.0),
		Seed:        Uint64Ptr(42),
	})
	if err != nil {
		t.Fatalf("GenerateSpeculativeNgram: %v", err)
	}
	if specText != refText {
		t.Fatalf("speculative ngram mismatch: got %q want %q", specText, refText)
	}
	if stats.TotalGenerated == 0 || stats.VerifySteps == 0 {
		t.Fatalf("unexpected spec stats: %+v", stats)
	}

	// 4. Multimodal EvalEmbedding + TurboQuant KV context
	tqCtx, err := NewContext(m, &ContextParams{NThreads: 1, TurboQuantKV: true, ZeroizeOnFree: true})
	if err != nil {
		t.Fatalf("NewContext(TurboQuantKV): %v", err)
	}
	defer tqCtx.Close()
	embVec := make([]float32, int(cfg.HiddenSize))
	for i := range embVec {
		embVec[i] = 0.1 * float32((i%5)-2)
	}
	embLogits, err := tqCtx.EvalEmbedding(embVec, 0)
	if err != nil || uint32(len(embLogits)) != cfg.VocabSize {
		t.Fatalf("EvalEmbedding(TurboQuantKV): len=%d err=%v", len(embLogits), err)
	}
}

func TestV5AccelAPIs(t *testing.T) {
	if bn := AccelBackendName(); bn == "" {
		t.Fatal("AccelBackendName() returned empty string")
	}
	if got := TurboQuantPackedBytesNBits(128, 2, 0); got != 34 {
		t.Fatalf("TurboQuantPackedBytesNBits(128,2,0) = %d, want 34", got)
	}
	if got := TurboQuantPackedBytesNBits(128, 3, AdaptiveKVFlagQJLResidual); got != 68 {
		t.Fatalf("TurboQuantPackedBytesNBits(128,3,QJL) = %d, want 68", got)
	}
	if got := RepackBytesRequired(DtypeQ4_0, 8, 256, RepackQ4_0R8); got != 1152 {
		t.Fatalf("RepackBytesRequired(Q4_0,8,256,R8) = %d, want 1152", got)
	}

	modelsDir := genTestModels(t)
	modelPath := filepath.Join(modelsDir, "tiny_llama_f32.asmie")
	m, err := LoadModelFile(modelPath, nil)
	if err != nil {
		t.Fatalf("LoadModelFile: %v", err)
	}
	defer m.Close()

	tidx, err := NewTokIndex(m)
	if err != nil {
		t.Fatalf("NewTokIndex: %v", err)
	}
	defer tidx.Close()
	ids, err := tidx.Tokenize("Hi", true)
	if err != nil || len(ids) == 0 {
		t.Fatalf("TokIndex.Tokenize: ids=%v err=%v", ids, err)
	}
	dec, err := tidx.DetokenizeBatch(ids[1:])
	if err != nil || dec == "" {
		t.Fatalf("TokIndex.DetokenizeBatch: dec=%q err=%v", dec, err)
	}

	gcache, err := NewJSONGrammarCache(m)
	if err != nil {
		t.Fatalf("NewJSONGrammarCache: %v", err)
	}
	defer gcache.Close()

	rcache, err := NewRadixCache(8, 16*1024*1024, 2)
	if err != nil {
		t.Fatalf("NewRadixCache: %v", err)
	}
	defer rcache.Close()

	ctx, err := NewContext(m, &ContextParams{NThreads: 1, ZeroizeOnFree: true})
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	defer ctx.Close()

	if err := ctx.SetTokIndex(tidx); err != nil {
		t.Fatalf("SetTokIndex: %v", err)
	}
	if err := ctx.SetGrammarCache(gcache); err != nil {
		t.Fatalf("SetGrammarCache: %v", err)
	}
	if err := ctx.SetSamplerExt(&SamplerExt{
		Flags:         SamplerExtFlagTopNSigma | SamplerExtFlagDRY,
		TopNSigma:     2.0,
		DRYMultiplier: 0.5,
	}); err != nil {
		t.Fatalf("SetSamplerExt: %v", err)
	}
	if _, err := ctx.EvalBatch(ids, 0); err != nil {
		t.Fatalf("EvalBatch: %v", err)
	}
	if err := rcache.Insert(ctx, ids); err != nil {
		t.Fatalf("RadixCache.Insert: %v", err)
	}
	if _, err := rcache.Stats(); err != nil {
		t.Fatalf("RadixCache.Stats: %v", err)
	}
	if err := ctx.ResetKV(); err != nil {
		t.Fatalf("ResetKV: %v", err)
	}
	if _, stats, err := ctx.GenerateSpeculativeTree(ids, 6, &GenParams{
		Temperature: Float32Ptr(0.0),
		Seed:        Uint64Ptr(42),
	}); err != nil || stats.TotalGenerated == 0 {
		t.Fatalf("GenerateSpeculativeTree: stats=%+v err=%v", stats, err)
	}
	_ = ctx.SetTokIndex(nil)
	_ = ctx.SetGrammarCache(nil)
	_ = ctx.SetSamplerExt(nil)
}
