package asmie

/*
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "asmie/asmie.h"

extern int asmieGoTokenCallback(uintptr_t handle_val, int32_t token_id,
                                char *piece, size_t piece_len);

static int asmie_go_frontier_token_trampoline(int32_t token_id, const char *piece,
                                              size_t piece_len, void *user_ctx) {
    if (!user_ctx) {
        return 0;
    }
    uintptr_t handle_val = *(const uintptr_t *)user_ctx;
    return asmieGoTokenCallback(handle_val, token_id, (char *)piece, piece_len);
}

static asmie_status_t asmie_go_generate_speculative_ngram(
    asmie_ctx_t *ctx,
    const int32_t *prompt,
    size_t n_prompt,
    uint32_t max_new_tokens,
    uint32_t ngram_len,
    uint32_t draft_k,
    const asmie_sampler_config_t *scfg,
    uintptr_t handle_val,
    asmie_spec_stats_t *stats) {
    uintptr_t local_handle = handle_val;
    asmie_token_cb cb = (local_handle != 0) ? asmie_go_frontier_token_trampoline : NULL;
    void *uctx = (local_handle != 0) ? (void *)&local_handle : NULL;
    return asmie_generate_speculative_ngram(ctx, prompt, n_prompt, max_new_tokens,
                                            ngram_len, draft_k, scfg, cb, uctx, stats);
}
*/
import "C"

import (
	"runtime/cgo"
	"strings"
	"sync"
	"unsafe"
)

// v0.4.0 Frontier LoRA & Radix Prefix constants.
const (
	LoraMagic         uint32 = C.ASMIE_LORA_MAGIC
	LoraVersion       uint16 = C.ASMIE_LORA_VERSION
	LoraFlagHasSHA256 uint32 = C.ASMIE_LORA_FLAG_HAS_SHA256

	LoraTargetWQ    uint32 = C.ASMIE_LORA_TARGET_WQ
	LoraTargetWK    uint32 = C.ASMIE_LORA_TARGET_WK
	LoraTargetWV    uint32 = C.ASMIE_LORA_TARGET_WV
	LoraTargetWO    uint32 = C.ASMIE_LORA_TARGET_WO
	LoraTargetWGate uint32 = C.ASMIE_LORA_TARGET_WGATE
	LoraTargetWUp   uint32 = C.ASMIE_LORA_TARGET_WUP
	LoraTargetWDown uint32 = C.ASMIE_LORA_TARGET_WDOWN

	PrefixMagic   uint32 = C.ASMIE_PREFIX_MAGIC
	PrefixVersion uint16 = C.ASMIE_PREFIX_VERSION
)

// FrontierBackendName returns the active v0.4.0 frontier SIMD backend label.
func FrontierBackendName() string {
	p := C.asmie_frontier_backend_name()
	if p == nil {
		return "unknown"
	}
	return C.GoString(p)
}

// ============================================================================
// 1. FWHT & TurboQuant 3-Bit KV Compression
// ============================================================================

// FWHTF32 runs an in-place orthonormal randomized Fast Walsh-Hadamard Transform.
func FWHTF32(x []float32, seed uint64) error {
	if len(x) == 0 {
		return &Error{Op: "asmie_fwht_f32", Status: StatusInvalidArg}
	}
	return checkStatus(
		C.asmie_fwht_f32((*C.float)(unsafe.Pointer(&x[0])), C.uint32_t(len(x)), C.uint64_t(seed)),
		"asmie_fwht_f32",
	)
}

// TurboQuantPackedBytes returns exact packed byte length for a d-dim 3-bit KV vector.
func TurboQuantPackedBytes(d uint32) uint32 {
	return uint32(C.asmie_turboquant_packed_bytes(C.uint32_t(d)))
}

// TurboQuantPack3Bit packs a pre-rotated FP32 KV vector into 3-bit Lloyd-Max codes.
func TurboQuantPack3Bit(srcRotated []float32) ([]byte, error) {
	if len(srcRotated) == 0 {
		return nil, &Error{Op: "asmie_turboquant_pack_3bit", Status: StatusInvalidArg}
	}
	d := uint32(len(srcRotated))
	need := TurboQuantPackedBytes(d)
	if need == 0 {
		return nil, &Error{Op: "asmie_turboquant_packed_bytes", Status: StatusInvalidArg}
	}
	dst := make([]byte, int(need))
	if err := checkStatus(
		C.asmie_turboquant_pack_3bit(
			(*C.uint8_t)(unsafe.Pointer(&dst[0])),
			(*C.float)(unsafe.Pointer(&srcRotated[0])),
			C.uint32_t(d),
		),
		"asmie_turboquant_pack_3bit",
	); err != nil {
		return nil, err
	}
	return dst, nil
}

// TurboQuantDot3Bit computes <qRotated, dequant(kPacked)> directly from 3-bit codes.
func TurboQuantDot3Bit(qRotated []float32, kPacked []byte) float32 {
	if len(qRotated) == 0 || len(kPacked) == 0 {
		return 0
	}
	d := uint32(len(qRotated))
	if uint32(len(kPacked)) < TurboQuantPackedBytes(d) {
		return 0
	}
	return float32(C.asmie_turboquant_dot_3bit(
		(*C.float)(unsafe.Pointer(&qRotated[0])),
		(*C.uint8_t)(unsafe.Pointer(&kPacked[0])),
		C.uint32_t(d),
	))
}

// TurboQuantUnpack3Bit unpacks 3-bit TurboQuant codes back into rotated FP32 values.
func TurboQuantUnpack3Bit(srcPacked []byte, d uint32) ([]float32, error) {
	need := TurboQuantPackedBytes(d)
	if d == 0 || need == 0 || uint32(len(srcPacked)) < need {
		return nil, &Error{Op: "asmie_turboquant_unpack_3bit", Status: StatusInvalidArg}
	}
	dst := make([]float32, int(d))
	if err := checkStatus(
		C.asmie_turboquant_unpack_3bit(
			(*C.float)(unsafe.Pointer(&dst[0])),
			(*C.uint8_t)(unsafe.Pointer(&srcPacked[0])),
			C.uint32_t(d),
		),
		"asmie_turboquant_unpack_3bit",
	); err != nil {
		return nil, err
	}
	return dst, nil
}

// ============================================================================
// 2. OCP MXFP4 Quantization & SIMD Microkernels
// ============================================================================

// QuantizeRowMXFP4 quantizes FP32 elements into 17-byte OCP MXFP4 blocks (32 elems/block).
func QuantizeRowMXFP4(src []float32) ([]byte, error) {
	if len(src) == 0 || len(src)%32 != 0 {
		return nil, &Error{Op: "asmie_quantize_row_mxfp4", Status: StatusInvalidArg}
	}
	dst := make([]byte, (len(src)/32)*17)
	C.asmie_quantize_row_mxfp4(
		unsafe.Pointer(&dst[0]),
		(*C.float)(unsafe.Pointer(&src[0])),
		C.size_t(len(src)),
	)
	return dst, nil
}

// DequantizeRowMXFP4 dequantizes OCP MXFP4 blocks back to n FP32 elements.
func DequantizeRowMXFP4(srcBlocks []byte, n int) ([]float32, error) {
	if n <= 0 || n%32 != 0 || len(srcBlocks) < (n/32)*17 {
		return nil, &Error{Op: "asmie_dequantize_row_mxfp4", Status: StatusInvalidArg}
	}
	dst := make([]float32, n)
	C.asmie_dequantize_row_mxfp4(
		(*C.float)(unsafe.Pointer(&dst[0])),
		unsafe.Pointer(&srcBlocks[0]),
		C.size_t(n),
	)
	return dst, nil
}

// VecDotMXFP4F32 computes <wBlocks, x> using native AVX2/NEON/portable MXFP4 kernels.
func VecDotMXFP4F32(wBlocks []byte, x []float32) (float32, error) {
	k := len(x)
	if k <= 0 || k%32 != 0 || len(wBlocks) < (k/32)*17 {
		return 0, &Error{Op: "asmie_vec_dot_mxfp4_f32", Status: StatusInvalidArg}
	}
	res := C.asmie_vec_dot_mxfp4_f32(
		unsafe.Pointer(&wBlocks[0]),
		(*C.float)(unsafe.Pointer(&x[0])),
		C.size_t(k),
	)
	return float32(res), nil
}

// GEMVMXFP4F32 computes y[m] = W_mxfp4[m, k] * x[k].
func GEMVMXFP4F32(wBlocks []byte, x []float32, m, k int) ([]float32, error) {
	if m <= 0 || k <= 0 || k%32 != 0 || len(x) < k {
		return nil, &Error{Op: "asmie_gemv_mxfp4_f32", Status: StatusInvalidArg}
	}
	rowBytes := (k / 32) * 17
	if len(wBlocks) < m*rowBytes {
		return nil, &Error{Op: "asmie_gemv_mxfp4_f32", Status: StatusBounds}
	}
	y := make([]float32, m)
	C.asmie_gemv_mxfp4_f32(
		(*C.float)(unsafe.Pointer(&y[0])),
		unsafe.Pointer(&wBlocks[0]),
		(*C.float)(unsafe.Pointer(&x[0])),
		C.size_t(m),
		C.size_t(k),
	)
	return y, nil
}

// ============================================================================
// 3. Gated DeltaNet Linear-Time Attention Step
// ============================================================================

// DeltaNetStepF32 updates recurrent state[dK*dV] in-place and returns out[dV].
func DeltaNetStepF32(state, q, k, v, gate []float32, alpha, beta float32, dK, dV uint32) ([]float32, error) {
	if dK == 0 || dV == 0 || len(state) < int(dK*dV) || len(q) < int(dK) || len(k) < int(dK) || len(v) < int(dV) {
		return nil, &Error{Op: "asmie_deltanet_step_f32", Status: StatusInvalidArg}
	}
	var gatePtr *C.float
	if len(gate) > 0 {
		if len(gate) < int(dV) {
			return nil, &Error{Op: "asmie_deltanet_step_f32", Status: StatusInvalidArg}
		}
		gatePtr = (*C.float)(unsafe.Pointer(&gate[0]))
	}
	out := make([]float32, int(dV))
	if err := checkStatus(
		C.asmie_deltanet_step_f32(
			(*C.float)(unsafe.Pointer(&out[0])),
			(*C.float)(unsafe.Pointer(&state[0])),
			(*C.float)(unsafe.Pointer(&q[0])),
			(*C.float)(unsafe.Pointer(&k[0])),
			(*C.float)(unsafe.Pointer(&v[0])),
			gatePtr,
			C.float(alpha),
			C.float(beta),
			C.uint32_t(dK),
			C.uint32_t(dV),
		),
		"asmie_deltanet_step_f32",
	); err != nil {
		return nil, err
	}
	return out, nil
}

// ============================================================================
// 4. Zero-Malloc Hot-Swappable LoRA Adapters (.asml)
// ============================================================================

// LoraLayerMatrices specifies optional per-layer FP32 low-rank matrices.
// Any nil pair disables that projection.
type LoraLayerMatrices struct {
	WqA, WqB       []float32
	WkA, WkB       []float32
	WvA, WvB       []float32
	WoA, WoB       []float32
	WGateA, WGateB []float32
	WUpA, WUpB     []float32
	WDownA, WDownB []float32
}

// Lora wraps a C asmie_lora_t handle backed purely by C memory for cgocheck2 safety.
type Lora struct {
	mu       sync.Mutex
	raw      *C.asmie_lora_t
	cLayers  *C.asmie_lora_layer_t
	cAllocs  []unsafe.Pointer
}

func allocCFloatSlice(src []float32, allocs *[]unsafe.Pointer) *C.float {
	if len(src) == 0 {
		return nil
	}
	nBytes := C.size_t(len(src)) * C.size_t(unsafe.Sizeof(float32(0)))
	p := C.malloc(nBytes)
	if p == nil {
		return nil
	}
	C.memcpy(p, unsafe.Pointer(&src[0]), nBytes)
	*allocs = append(*allocs, p)
	return (*C.float)(p)
}

// NewLora constructs an in-memory LoRA adapter from per-layer matrices.
func NewLora(rank uint32, alpha float32, hiddenSize, kvDim, ffnDim uint32, layers []LoraLayerMatrices) (*Lora, error) {
	if rank == 0 || len(layers) == 0 || hiddenSize == 0 {
		return nil, &Error{Op: "NewLora", Status: StatusInvalidArg}
	}
	raw := (*C.asmie_lora_t)(C.calloc(1, C.sizeof_asmie_lora_t))
	if raw == nil {
		return nil, &Error{Op: "calloc(asmie_lora_t)", Status: StatusOOM}
	}
	cLayers := (*C.asmie_lora_layer_t)(C.calloc(C.size_t(len(layers)), C.sizeof_asmie_lora_layer_t))
	if cLayers == nil {
		C.free(unsafe.Pointer(raw))
		return nil, &Error{Op: "calloc(asmie_lora_layer_t)", Status: StatusOOM}
	}
	var allocs []unsafe.Pointer
	layerSlice := unsafe.Slice(cLayers, len(layers))
	for i, l := range layers {
		layerSlice[i].wq_a = allocCFloatSlice(l.WqA, &allocs)
		layerSlice[i].wq_b = allocCFloatSlice(l.WqB, &allocs)
		layerSlice[i].wk_a = allocCFloatSlice(l.WkA, &allocs)
		layerSlice[i].wk_b = allocCFloatSlice(l.WkB, &allocs)
		layerSlice[i].wv_a = allocCFloatSlice(l.WvA, &allocs)
		layerSlice[i].wv_b = allocCFloatSlice(l.WvB, &allocs)
		layerSlice[i].wo_a = allocCFloatSlice(l.WoA, &allocs)
		layerSlice[i].wo_b = allocCFloatSlice(l.WoB, &allocs)
		layerSlice[i].w_gate_a = allocCFloatSlice(l.WGateA, &allocs)
		layerSlice[i].w_gate_b = allocCFloatSlice(l.WGateB, &allocs)
		layerSlice[i].w_up_a = allocCFloatSlice(l.WUpA, &allocs)
		layerSlice[i].w_up_b = allocCFloatSlice(l.WUpB, &allocs)
		layerSlice[i].w_down_a = allocCFloatSlice(l.WDownA, &allocs)
		layerSlice[i].w_down_b = allocCFloatSlice(l.WDownB, &allocs)
	}
	if err := checkStatus(
		C.asmie_lora_init(
			raw,
			C.uint32_t(len(layers)),
			C.uint32_t(rank),
			C.float(alpha),
			C.uint32_t(hiddenSize),
			C.uint32_t(kvDim),
			C.uint32_t(ffnDim),
			cLayers,
		),
		"asmie_lora_init",
	); err != nil {
		for _, p := range allocs {
			C.free(p)
		}
		C.free(unsafe.Pointer(cLayers))
		C.free(unsafe.Pointer(raw))
		return nil, err
	}
	return &Lora{raw: raw, cLayers: cLayers, cAllocs: allocs}, nil
}

// LoadLoraFile loads an .asml LoRA adapter from disk with optional SHA-256 pinning.
func LoadLoraFile(path string, expectedSHA256 *[32]byte) (*Lora, error) {
	if path == "" {
		return nil, &Error{Op: "LoadLoraFile", Status: StatusInvalidArg}
	}
	raw := (*C.asmie_lora_t)(C.calloc(1, C.sizeof_asmie_lora_t))
	if raw == nil {
		return nil, &Error{Op: "calloc(asmie_lora_t)", Status: StatusOOM}
	}
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	var shaPtr *C.uint8_t
	if expectedSHA256 != nil {
		shaPtr = (*C.uint8_t)(unsafe.Pointer(&expectedSHA256[0]))
	}
	if err := checkStatus(C.asmie_lora_load_file(raw, cPath, shaPtr), "asmie_lora_load_file"); err != nil {
		C.free(unsafe.Pointer(raw))
		return nil, err
	}
	return &Lora{raw: raw}, nil
}

// ExportFile serializes the LoRA adapter to an .asml container.
func (l *Lora) ExportFile(path string, flags uint32) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.raw == nil {
		return &Error{Op: "Lora.ExportFile", Status: StatusState}
	}
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	return checkStatus(C.asmie_lora_export_file(l.raw, cPath, C.uint32_t(flags)), "asmie_lora_export_file")
}

// SHA256 returns the 32-byte digest recorded on the LoRA adapter.
func (l *Lora) SHA256() [32]byte {
	l.mu.Lock()
	defer l.mu.Unlock()
	var out [32]byte
	if l.raw != nil {
		for i := 0; i < 32; i++ {
			out[i] = byte(l.raw.sha256[i])
		}
	}
	return out
}

// Rank returns the LoRA rank.
func (l *Lora) Rank() uint32 {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.raw == nil {
		return 0
	}
	return uint32(l.raw.rank)
}

// Close releases all native resources held by the LoRA adapter.
func (l *Lora) Close() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.raw != nil {
		C.asmie_lora_free(l.raw)
		C.free(unsafe.Pointer(l.raw))
		l.raw = nil
	}
	if l.cLayers != nil {
		C.free(unsafe.Pointer(l.cLayers))
		l.cLayers = nil
	}
	for _, p := range l.cAllocs {
		C.free(p)
	}
	l.cAllocs = nil
	return nil
}

// AttachLora hot-swaps a LoRA adapter onto this inference Context.
func (c *Context) AttachLora(lora *Lora) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return err
	}
	if lora == nil || lora.raw == nil {
		return &Error{Op: "asmie_ctx_attach_lora", Status: StatusInvalidArg}
	}
	return checkStatus(C.asmie_ctx_attach_lora(c.raw, lora.raw), "asmie_ctx_attach_lora")
}

// DetachLora removes any attached LoRA adapter (restoring 0% overhead base weights).
func (c *Context) DetachLora() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return err
	}
	C.asmie_ctx_detach_lora(c.raw)
	return nil
}

// ============================================================================
// 5. Radix Prefix KV + Recurrent State Snapshot / Restore
// ============================================================================

// PrefixSize returns the exact byte size needed to snapshot active KV/recurrent state.
func (c *Context) PrefixSize() (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return 0, err
	}
	return int(C.asmie_ctx_prefix_size(c.raw)), nil
}

// PrefixSave serializes active KV cache, recurrent state, and CRC32 into an ASPX snapshot.
func (c *Context) PrefixSave() ([]byte, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return nil, err
	}
	sz := C.asmie_ctx_prefix_size(c.raw)
	if sz == 0 {
		return nil, &Error{Op: "asmie_ctx_prefix_size", Status: StatusState}
	}
	buf := make([]byte, int(sz))
	var outBytes C.size_t
	if err := checkStatus(
		C.asmie_ctx_prefix_save(
			c.raw,
			(*C.uint8_t)(unsafe.Pointer(&buf[0])),
			sz,
			&outBytes,
		),
		"asmie_ctx_prefix_save",
	); err != nil {
		return nil, err
	}
	return buf[:int(outBytes)], nil
}

// PrefixRestore validates CRC32 and model geometry, then restores a prefix snapshot.
func (c *Context) PrefixRestore(snapshot []byte) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return err
	}
	if len(snapshot) == 0 {
		return &Error{Op: "asmie_ctx_prefix_restore", Status: StatusInvalidArg}
	}
	return checkStatus(
		C.asmie_ctx_prefix_restore(
			c.raw,
			(*C.uint8_t)(unsafe.Pointer(&snapshot[0])),
			C.size_t(len(snapshot)),
		),
		"asmie_ctx_prefix_restore",
	)
}

// ============================================================================
// 6. Training-Free N-Gram Speculative Decoding & Multimodal Embedding Eval
// ============================================================================

// SpecStats mirrors C asmie_spec_stats_t.
type SpecStats struct {
	TotalDrafted   uint64
	TotalAccepted  uint64
	VerifySteps    uint64
	TotalGenerated uint64
	ElapsedNS      uint64
}

// GenerateSpeculativeNgram runs lossless prompt-lookup N-gram speculative decoding.
func (c *Context) GenerateSpeculativeNgram(
	promptTokens []int32,
	maxNewTokens, ngramLen, draftK uint32,
	params *GenParams,
) (string, SpecStats, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return "", SpecStats{}, err
	}
	var gp GenParams
	if params != nil {
		gp = *params
	}
	cGen := gp.toC(c.model)
	scfg := cGen.sampler

	var sb strings.Builder
	userCB := gp.OnToken
	wrapper := TokenCallback(func(tokenID int32, piece string) bool {
		sb.WriteString(piece)
		if userCB != nil {
			return userCB(tokenID, piece)
		}
		return true
	})
	h := cgo.NewHandle(wrapper)
	defer h.Delete()

	var promptPtr *C.int32_t
	var dummy C.int32_t
	if len(promptTokens) > 0 {
		promptPtr = (*C.int32_t)(unsafe.Pointer(&promptTokens[0]))
	} else {
		promptPtr = &dummy
	}

	var rawStats C.asmie_spec_stats_t
	if err := checkStatus(
		C.asmie_go_generate_speculative_ngram(
			c.raw,
			promptPtr,
			C.size_t(len(promptTokens)),
			C.uint32_t(maxNewTokens),
			C.uint32_t(ngramLen),
			C.uint32_t(draftK),
			&scfg,
			C.uintptr_t(h),
			&rawStats,
		),
		"asmie_generate_speculative_ngram",
	); err != nil {
		return "", SpecStats{}, err
	}
	return sb.String(), SpecStats{
		TotalDrafted:   uint64(rawStats.total_drafted),
		TotalAccepted:  uint64(rawStats.total_accepted),
		VerifySteps:    uint64(rawStats.verify_steps),
		TotalGenerated: uint64(rawStats.total_generated),
		ElapsedNS:      uint64(rawStats.elapsed_ns),
	}, nil
}

// EvalEmbedding feeds an external FP32 embedding vector directly into the Transformer.
func (c *Context) EvalEmbedding(embVec []float32, pos uint32) ([]float32, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return nil, err
	}
	if len(embVec) == 0 {
		return nil, &Error{Op: "asmie_eval_embedding", Status: StatusInvalidArg}
	}
	vocab := int(c.model.raw.cfg.vocab_size)
	logits := make([]float32, vocab)
	var logitsPtr *C.float
	if vocab > 0 {
		logitsPtr = (*C.float)(unsafe.Pointer(&logits[0]))
	}
	if err := checkStatus(
		C.asmie_eval_embedding(
			c.raw,
			(*C.float)(unsafe.Pointer(&embVec[0])),
			C.uint32_t(len(embVec)),
			C.uint32_t(pos),
			logitsPtr,
		),
		"asmie_eval_embedding",
	); err != nil {
		return nil, err
	}
	return logits, nil
}

// ============================================================================
// 7. Multimodal Edge Preprocessing (Audio Mel + Vision Patch Embed + Projector)
// ============================================================================

// MelConfig mirrors C asmie_mel_config_t.
type MelConfig struct {
	SampleRate uint32
	NFft       uint32
	HopLength  uint32
	NMels      uint32
	FMin       float32
	FMax       float32
}

func (m MelConfig) toC() C.asmie_mel_config_t {
	return C.asmie_mel_config_t{
		sample_rate: C.uint32_t(m.SampleRate),
		n_fft:       C.uint32_t(m.NFft),
		hop_length:  C.uint32_t(m.HopLength),
		n_mels:      C.uint32_t(m.NMels),
		f_min:       C.float(m.FMin),
		f_max:       C.float(m.FMax),
	}
}

// AudioMelFrames returns the exact number of Mel spectrogram output frames.
func AudioMelFrames(nSamples int, cfg MelConfig) uint32 {
	if nSamples <= 0 {
		return 0
	}
	cCfg := cfg.toC()
	return uint32(C.asmie_audio_mel_frames(C.size_t(nSamples), &cCfg))
}

// AudioMelSpectrogram computes log-Mel spectrogram frames from FP32 mono audio.
func AudioMelSpectrogram(pcmF32 []float32, cfg MelConfig) ([]float32, uint32, error) {
	frames := AudioMelFrames(len(pcmF32), cfg)
	if frames == 0 || cfg.NMels == 0 {
		return nil, 0, &Error{Op: "asmie_audio_mel_spectrogram", Status: StatusInvalidArg}
	}
	cCfg := cfg.toC()
	out := make([]float32, int(frames)*int(cfg.NMels))
	var outFrames C.uint32_t
	if err := checkStatus(
		C.asmie_audio_mel_spectrogram(
			(*C.float)(unsafe.Pointer(&out[0])),
			C.size_t(len(out)),
			(*C.float)(unsafe.Pointer(&pcmF32[0])),
			C.size_t(len(pcmF32)),
			&cCfg,
			&outFrames,
		),
		"asmie_audio_mel_spectrogram",
	); err != nil {
		return nil, 0, err
	}
	return out, uint32(outFrames), nil
}

// AudioMelSpectrogramPCM16 computes log-Mel spectrogram frames from signed 16-bit PCM.
func AudioMelSpectrogramPCM16(pcm16 []int16, cfg MelConfig) ([]float32, uint32, error) {
	frames := AudioMelFrames(len(pcm16), cfg)
	if frames == 0 || cfg.NMels == 0 {
		return nil, 0, &Error{Op: "asmie_audio_mel_spectrogram_pcm16", Status: StatusInvalidArg}
	}
	cCfg := cfg.toC()
	out := make([]float32, int(frames)*int(cfg.NMels))
	var outFrames C.uint32_t
	if err := checkStatus(
		C.asmie_audio_mel_spectrogram_pcm16(
			(*C.float)(unsafe.Pointer(&out[0])),
			C.size_t(len(out)),
			(*C.int16_t)(unsafe.Pointer(&pcm16[0])),
			C.size_t(len(pcm16)),
			&cCfg,
			&outFrames,
		),
		"asmie_audio_mel_spectrogram_pcm16",
	); err != nil {
		return nil, 0, err
	}
	return out, uint32(outFrames), nil
}

// VisionConfig mirrors C asmie_vision_config_t.
type VisionConfig struct {
	Width     uint32
	Height    uint32
	PatchSize uint32
	EmbedDim  uint32
	Mean      [3]float32
	Std       [3]float32
}

func (v VisionConfig) toC() C.asmie_vision_config_t {
	var raw C.asmie_vision_config_t
	raw.width = C.uint32_t(v.Width)
	raw.height = C.uint32_t(v.Height)
	raw.patch_size = C.uint32_t(v.PatchSize)
	raw.embed_dim = C.uint32_t(v.EmbedDim)
	for i := 0; i < 3; i++ {
		raw.mean[i] = C.float(v.Mean[i])
		raw.std[i] = C.float(v.Std[i])
	}
	return raw
}

// VisionPatchEmbed encodes an RGB888 image into patch embeddings with 2D pos-embed + LayerNorm.
func VisionPatchEmbed(
	rgb888 []byte,
	srcW, srcH uint32,
	cfg VisionConfig,
	projW, projB []float32,
) ([]float32, uint32, error) {
	if cfg.PatchSize == 0 || cfg.Width%cfg.PatchSize != 0 || cfg.Height%cfg.PatchSize != 0 ||
		cfg.EmbedDim == 0 || len(rgb888) == 0 || len(projW) == 0 {
		return nil, 0, &Error{Op: "asmie_vision_patch_embed", Status: StatusInvalidArg}
	}
	nPatches := (cfg.Width / cfg.PatchSize) * (cfg.Height / cfg.PatchSize)
	out := make([]float32, int(nPatches)*int(cfg.EmbedDim))
	cCfg := cfg.toC()
	var biasPtr *C.float
	if len(projB) > 0 {
		if uint32(len(projB)) < cfg.EmbedDim {
			return nil, 0, &Error{Op: "asmie_vision_patch_embed", Status: StatusInvalidArg}
		}
		biasPtr = (*C.float)(unsafe.Pointer(&projB[0]))
	}
	var outPatches C.uint32_t
	if err := checkStatus(
		C.asmie_vision_patch_embed(
			(*C.float)(unsafe.Pointer(&out[0])),
			C.size_t(len(out)),
			(*C.uint8_t)(unsafe.Pointer(&rgb888[0])),
			C.uint32_t(srcW),
			C.uint32_t(srcH),
			&cCfg,
			(*C.float)(unsafe.Pointer(&projW[0])),
			biasPtr,
			&outPatches,
		),
		"asmie_vision_patch_embed",
	); err != nil {
		return nil, 0, err
	}
	return out, uint32(outPatches), nil
}

// LinearProjectF32 projects [nTokens, inDim] -> [nTokens, outDim] across modalities.
func LinearProjectF32(in, weight, bias []float32, nTokens, inDim, outDim uint32) ([]float32, error) {
	if nTokens == 0 || inDim == 0 || outDim == 0 ||
		len(in) < int(nTokens*inDim) || len(weight) < int(outDim*inDim) {
		return nil, &Error{Op: "asmie_linear_project_f32", Status: StatusInvalidArg}
	}
	var biasPtr *C.float
	if len(bias) > 0 {
		if uint32(len(bias)) < outDim {
			return nil, &Error{Op: "asmie_linear_project_f32", Status: StatusInvalidArg}
		}
		biasPtr = (*C.float)(unsafe.Pointer(&bias[0]))
	}
	out := make([]float32, int(nTokens*outDim))
	if err := checkStatus(
		C.asmie_linear_project_f32(
			(*C.float)(unsafe.Pointer(&out[0])),
			(*C.float)(unsafe.Pointer(&in[0])),
			(*C.float)(unsafe.Pointer(&weight[0])),
			biasPtr,
			C.uint32_t(nTokens),
			C.uint32_t(inDim),
			C.uint32_t(outDim),
		),
		"asmie_linear_project_f32",
	); err != nil {
		return nil, err
	}
	return out, nil
}
