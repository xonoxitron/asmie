// Package asmie provides zero-dependency idiomatic Go cgo bindings directly
// linked against libasmie (ASMIE - Assembly Inference Engine).
package asmie

/*
#cgo CFLAGS: -I${SRCDIR}/../../include
#cgo linux LDFLAGS: -L${SRCDIR}/../../build/native -lasmie -lm -lpthread
#cgo darwin LDFLAGS: -L${SRCDIR}/../../build/native -lasmie -lm
#cgo windows LDFLAGS: -L${SRCDIR}/../../build/native -lasmie

#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "asmie/asmie.h"

extern int asmieGoTokenCallback(uintptr_t handle_val, int32_t token_id,
                                char *piece, size_t piece_len);

static int asmie_go_token_trampoline(int32_t token_id, const char *piece,
                                     size_t piece_len, void *user_ctx) {
    if (!user_ctx) {
        return 0;
    }
    uintptr_t handle_val = *(const uintptr_t *)user_ctx;
    return asmieGoTokenCallback(handle_val, token_id, (char *)piece, piece_len);
}

static asmie_status_t asmie_go_generate_tokens(asmie_ctx_t *ctx,
                                               const int32_t *prompt_tokens,
                                               uint32_t n_prompt,
                                               asmie_gen_params_t *params,
                                               int32_t *out_tokens,
                                               uint32_t *n_generated_out,
                                               uintptr_t handle_val) {
    uintptr_t local_handle = handle_val;
    if (local_handle != 0) {
        params->on_token = asmie_go_token_trampoline;
        params->user_ctx = &local_handle;
    } else {
        params->on_token = NULL;
        params->user_ctx = NULL;
    }
    return asmie_generate_tokens(ctx, prompt_tokens, n_prompt, params,
                                 out_tokens, n_generated_out);
}

static asmie_status_t asmie_go_generate_text(asmie_ctx_t *ctx,
                                             const char *prompt,
                                             size_t prompt_len,
                                             asmie_gen_params_t *params,
                                             uintptr_t handle_val) {
    uintptr_t local_handle = handle_val;
    if (local_handle != 0) {
        params->on_token = asmie_go_token_trampoline;
        params->user_ctx = &local_handle;
    } else {
        params->on_token = NULL;
        params->user_ctx = NULL;
    }
    return asmie_generate_text(ctx, prompt, prompt_len, params);
}

static asmie_status_t asmie_go_grammar_init_enum(asmie_grammar_t *g,
                                                 char **choices,
                                                 uint32_t n_choices) {
    return asmie_grammar_init_enum(g, (const char * const *)choices, n_choices);
}
*/
import "C"

import (
	"encoding/hex"
	"errors"
	"fmt"
	"runtime/cgo"
	"strings"
	"sync"
	"unsafe"
)

// Status represents a C asmie_status_t error code.
type Status int32

const (
	StatusOK             Status = C.ASMIE_OK
	StatusInvalidArg     Status = C.ASMIE_ERR_INVALID_ARG
	StatusOOM            Status = C.ASMIE_ERR_OOM
	StatusIO             Status = C.ASMIE_ERR_IO
	StatusFormat         Status = C.ASMIE_ERR_FORMAT
	StatusUnsupported    Status = C.ASMIE_ERR_UNSUPPORTED
	StatusCorrupt        Status = C.ASMIE_ERR_CORRUPT
	StatusAlign          Status = C.ASMIE_ERR_ALIGN
	StatusBounds         Status = C.ASMIE_ERR_BOUNDS
	StatusNotFound       Status = C.ASMIE_ERR_NOT_FOUND
	StatusState          Status = C.ASMIE_ERR_STATE
	StatusOverflow       Status = C.ASMIE_ERR_OVERFLOW
	StatusInternal       Status = C.ASMIE_ERR_INTERNAL
)

func (s Status) String() string {
	return C.GoString(C.asmie_status_str(C.asmie_status_t(s)))
}

// Error wraps a non-OK asmie_status_t returned by libasmie.
type Error struct {
	Op     string
	Status Status
}

func (e *Error) Error() string {
	return fmt.Sprintf("asmie: %s failed: %s (%d)", e.Op, e.Status.String(), int32(e.Status))
}

func checkStatus(st C.asmie_status_t, op string) error {
	if st == C.ASMIE_OK {
		return nil
	}
	return &Error{Op: op, Status: Status(st)}
}

// Dtype mirrors C asmie_dtype_t.
type Dtype uint32

const (
	DtypeF32        Dtype = C.ASMIE_DTYPE_F32
	DtypeF16        Dtype = C.ASMIE_DTYPE_F16
	DtypeBF16       Dtype = C.ASMIE_DTYPE_BF16
	DtypeQ8_0       Dtype = C.ASMIE_DTYPE_Q8_0
	DtypeQ4_0       Dtype = C.ASMIE_DTYPE_Q4_0
	DtypeQ4_1       Dtype = C.ASMIE_DTYPE_Q4_1
	DtypeQ4_K       Dtype = C.ASMIE_DTYPE_Q4_K
	DtypeQ6_K       Dtype = C.ASMIE_DTYPE_Q6_K
	DtypeQ8_K       Dtype = C.ASMIE_DTYPE_Q8_K
	DtypeTQ1_58     Dtype = C.ASMIE_DTYPE_TQ1_58
	DtypeTQ1_58Tile Dtype = C.ASMIE_DTYPE_TQ1_58_TILE
	DtypeTQ1_0      Dtype = C.ASMIE_DTYPE_TQ1_0
	DtypeTQ2_0      Dtype = C.ASMIE_DTYPE_TQ2_0
	DtypeI8         Dtype = C.ASMIE_DTYPE_I8
	DtypeI16        Dtype = C.ASMIE_DTYPE_I16
	DtypeI32        Dtype = C.ASMIE_DTYPE_I32
	DtypeU8         Dtype = C.ASMIE_DTYPE_U8
	DtypeMXFP4      Dtype = C.ASMIE_DTYPE_MXFP4
)

func (d Dtype) String() string {
	return C.GoString(C.asmie_dtype_name(C.asmie_dtype_t(d)))
}

// Format mirrors C asmie_format_t.
type Format uint32

const (
	FormatAuto        Format = C.ASMIE_FMT_AUTO
	FormatASMIE       Format = C.ASMIE_FMT_ASMIE
	FormatGGUF        Format = C.ASMIE_FMT_GGUF
	FormatSafeTensors Format = C.ASMIE_FMT_SAFETENSORS
	FormatONNX        Format = C.ASMIE_FMT_ONNX
	FormatLlama2C     Format = C.ASMIE_FMT_LLAMA2C
)

func (f Format) String() string {
	return C.GoString(C.asmie_format_name(C.asmie_format_t(f)))
}

// SpecMode mirrors C asmie_spec_mode_t.
type SpecMode uint32

const (
	SpecNone       SpecMode = C.ASMIE_SPEC_NONE
	SpecNgram      SpecMode = C.ASMIE_SPEC_NGRAM
	SpecLayerSkip  SpecMode = C.ASMIE_SPEC_LAYERSKIP
	SpecDraftModel SpecMode = C.ASMIE_SPEC_DRAFT_MODEL
)

// ISA capability bitmask constants (subset of asmie_platform.h).
const (
	ISANone           uint64 = C.ASMIE_ISA_NONE
	ISAPortable       uint64 = C.ASMIE_ISA_PORTABLE
	ISAX86SSE2        uint64 = C.ASMIE_ISA_X86_SSE2
	ISAX86AVX2        uint64 = C.ASMIE_ISA_X86_AVX2
	ISAX86AVX512F     uint64 = C.ASMIE_ISA_X86_AVX512F
	ISAX86AVXVNNI     uint64 = C.ASMIE_ISA_X86_AVX_VNNI
	ISAARM64NEON      uint64 = C.ASMIE_ISA_ARM64_NEON
	ISAARM64DotProd   uint64 = C.ASMIE_ISA_ARM64_DOTPROD
	ISAARM64I8MM      uint64 = C.ASMIE_ISA_ARM64_I8MM
	ISAARM64SVE2      uint64 = C.ASMIE_ISA_ARM64_SVE2
	ISARVRVV10        uint64 = C.ASMIE_ISA_RV_RVV_1_0
	ISAWasmSIMD128    uint64 = C.ASMIE_ISA_WASM_SIMD128
)

// File export flags matching ASMIE_FILE_FLAG_*.
const (
	FileFlagXIPReady  uint32 = C.ASMIE_FILE_FLAG_XIP_READY
	FileFlagLUTPacked uint32 = C.ASMIE_FILE_FLAG_LUT_PACKED
	FileFlagHasVocab  uint32 = C.ASMIE_FILE_FLAG_HAS_VOCAB
	FileFlagHasCRC32  uint32 = C.ASMIE_FILE_FLAG_HAS_CRC32
	FileFlagHasSHA256 uint32 = C.ASMIE_FILE_FLAG_HAS_SHA256
)

// Context behavior flags matching ASMIE_CTX_FLAG_*.
const (
	CtxFlagZeroizeOnFree      uint32 = C.ASMIE_CTX_FLAG_ZEROIZE_ON_FREE
	CtxFlagProfile            uint32 = C.ASMIE_CTX_FLAG_PROFILE
	CtxFlagTurboQuantKV       uint32 = C.ASMIE_CTX_FLAG_TURBOQUANT_KV
	CtxFlagAdaptiveTurboQuant uint32 = C.ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT
	CtxFlagRepackWeights      uint32 = C.ASMIE_CTX_FLAG_REPACK_WEIGHTS
	CtxFlagFastTokenizer      uint32 = C.ASMIE_CTX_FLAG_FAST_TOKENIZER
	CtxFlagFlashAttnV2        uint32 = C.ASMIE_CTX_FLAG_FLASH_ATTN_V2
)

// Architecture, layer, and KV quantization constants (v0.4.0 frontier additions).
const (
	ArchQwen3Next uint32 = C.ASMIE_ARCH_QWEN3_NEXT
	ArchLlama4    uint32 = C.ASMIE_ARCH_LLAMA4
	ArchGemma3    uint32 = C.ASMIE_ARCH_GEMMA3

	LayerGatedDeltaNet uint32 = C.ASMIE_LAYER_GATED_DELTANET

	LayerFlagNoPE          uint32 = C.ASMIE_LAYER_FLAG_NOPE
	LayerFlagQKNorm        uint32 = C.ASMIE_LAYER_FLAG_QK_NORM
	LayerFlagAttnOutGate   uint32 = C.ASMIE_LAYER_FLAG_ATTN_OUT_GATE
	LayerFlagSlidingWindow uint32 = C.ASMIE_LAYER_FLAG_SLIDING_WINDOW

	KVTurboQuant uint32 = C.ASMIE_KV_TURBOQUANT
)

// Sandbox flags and active layer constants.
const (
	SandboxAllowStdout    uint32 = C.ASMIE_SANDBOX_ALLOW_STDOUT
	SandboxAllowNetClient uint32 = C.ASMIE_SANDBOX_ALLOW_NET_CLIENT
	SandboxAllowNetServer uint32 = C.ASMIE_SANDBOX_ALLOW_NET_SERVER
	SandboxAllowFSRead    uint32 = C.ASMIE_SANDBOX_ALLOW_FS_READ
	SandboxStrict         uint32 = C.ASMIE_SANDBOX_STRICT

	SandboxLayerNoNewPrivs uint32 = C.ASMIE_SANDBOX_LAYER_NO_NEW_PRIVS
	SandboxLayerRlimit     uint32 = C.ASMIE_SANDBOX_LAYER_RLIMIT
	SandboxLayerSeccomp    uint32 = C.ASMIE_SANDBOX_LAYER_SECCOMP
	SandboxLayerLandlock   uint32 = C.ASMIE_SANDBOX_LAYER_LANDLOCK
)

// ============================================================================
// Platform, ISA & Crypto Utilities
// ============================================================================

// Version returns the compiled ASMIE header version string.
func Version() string {
	return C.ASMIE_VERSION_STRING
}

// DetectISA returns the runtime-probed host ISA capability bitmask.
func DetectISA() uint64 {
	return uint64(C.asmie_cpu_detect_isa())
}

// CheckISA validates requestedISA fail-closed against the host CPU.
// Returns the missing feature bitmask and StatusUnsupported if unavailable.
func CheckISA(requestedISA uint64) (uint64, error) {
	var missing C.uint64_t
	st := C.asmie_cpu_check_isa(C.uint64_t(requestedISA), &missing)
	if st != C.ASMIE_OK {
		return uint64(missing), &Error{Op: "asmie_cpu_check_isa", Status: Status(st)}
	}
	return 0, nil
}

// ISAName returns the human-readable name for a single ISA capability bit.
func ISAName(bit uint64) string {
	return C.GoString(C.asmie_isa_name(C.uint64_t(bit)))
}

// CPUInfo holds host CPU topology and ISA feature metadata.
type CPUInfo struct {
	ISAFlags       uint64
	NumCores       uint32
	L1DBytes       uint32
	L2Bytes        uint32
	L3Bytes        uint32
	CachelineBytes uint32
	VlenBytes      uint32
	ArchName       string
}

// GetCPUInfo queries host CPU and cache capabilities.
func GetCPUInfo() CPUInfo {
	var raw C.asmie_cpu_info_t
	C.asmie_cpu_get_info(&raw)
	return CPUInfo{
		ISAFlags:       uint64(raw.isa_flags),
		NumCores:       uint32(raw.num_cores),
		L1DBytes:       uint32(raw.l1d_bytes),
		L2Bytes:        uint32(raw.l2_bytes),
		L3Bytes:        uint32(raw.l3_bytes),
		CachelineBytes: uint32(raw.cacheline_bytes),
		VlenBytes:      uint32(raw.vlen_bytes),
		ArchName:       C.GoString(&raw.arch_name[0]),
	}
}

// SHA256 computes a FIPS 180-4 SHA-256 digest using libasmie's freestanding implementation.
func SHA256(data []byte) [32]byte {
	var out [32]byte
	var ptr unsafe.Pointer
	if len(data) > 0 {
		ptr = unsafe.Pointer(&data[0])
	}
	C.asmie_sha256(ptr, C.size_t(len(data)), (*C.uint8_t)(unsafe.Pointer(&out[0])))
	return out
}

// SHA256Hex returns the lowercase 64-character hexadecimal SHA-256 digest.
func SHA256Hex(data []byte) string {
	d := SHA256(data)
	return hex.EncodeToString(d[:])
}

// HMACSHA256 computes an RFC 2104 HMAC-SHA256 MAC using libasmie.
func HMACSHA256(key, data []byte) [32]byte {
	var out [32]byte
	var kPtr, dPtr unsafe.Pointer
	if len(key) > 0 {
		kPtr = unsafe.Pointer(&key[0])
	}
	if len(data) > 0 {
		dPtr = unsafe.Pointer(&data[0])
	}
	C.asmie_hmac_sha256(kPtr, C.size_t(len(key)), dPtr, C.size_t(len(data)),
		(*C.uint8_t)(unsafe.Pointer(&out[0])))
	return out
}

// ConstantTimeEqual performs constant-time byte slice comparison via libasmie.
func ConstantTimeEqual(a, b []byte) bool {
	if len(a) != len(b) {
		return false
	}
	if len(a) == 0 {
		return true
	}
	return bool(C.asmie_ct_memeq(unsafe.Pointer(&a[0]), unsafe.Pointer(&b[0]), C.size_t(len(a))))
}

// SecureZero scrubs a byte slice with a compiler barrier preventing dead-store elimination.
func SecureZero(buf []byte) {
	if len(buf) == 0 {
		return
	}
	C.asmie_secure_zero(unsafe.Pointer(&buf[0]), C.size_t(len(buf)))
}

// SandboxConfig configures irreversible OS process confinement (Linux seccomp/Landlock).
type SandboxConfig struct {
	Flags         uint32
	RlimitCPUSecs uint32
	RlimitASBytes uint64
	ReadonlyPath  string
}

// SandboxStatus reports active kernel confinement layers.
type SandboxStatus struct {
	ActiveLayers uint32
}

// SandboxLock applies irreversible process confinement.
func SandboxLock(cfg SandboxConfig) (SandboxStatus, error) {
	var raw C.asmie_sandbox_cfg_t
	raw.flags = C.uint32_t(cfg.Flags)
	raw.rlimit_cpu_secs = C.uint32_t(cfg.RlimitCPUSecs)
	raw.rlimit_as_bytes = C.uint64_t(cfg.RlimitASBytes)
	var cPath *C.char
	if cfg.ReadonlyPath != "" {
		cPath = C.CString(cfg.ReadonlyPath)
		defer C.free(unsafe.Pointer(cPath))
		raw.readonly_path = cPath
	}
	var stOut C.asmie_sandbox_status_t
	if err := checkStatus(C.asmie_sandbox_lock(&raw, &stOut), "asmie_sandbox_lock"); err != nil {
		return SandboxStatus{}, err
	}
	return SandboxStatus{ActiveLayers: uint32(stOut.active_layers)}, nil
}

// ============================================================================
// Constrained Decoding Grammar (JSON / ENUM FSM)
// ============================================================================

// Grammar wraps a zero-malloc C asmie_grammar_t state machine.
// Call Close() when finished to release C backing allocations.
type Grammar struct {
	mu       sync.Mutex
	raw      *C.asmie_grammar_t
	cChoices []*C.char
	cPtrArr  **C.char
}

// NewJSONGrammar creates a strict RFC 8259 JSON constrained decoding grammar.
func NewJSONGrammar() (*Grammar, error) {
	raw := (*C.asmie_grammar_t)(C.calloc(1, C.sizeof_asmie_grammar_t))
	if raw == nil {
		return nil, &Error{Op: "calloc(asmie_grammar_t)", Status: StatusOOM}
	}
	if err := checkStatus(C.asmie_grammar_init_json(raw), "asmie_grammar_init_json"); err != nil {
		C.free(unsafe.Pointer(raw))
		return nil, err
	}
	return &Grammar{raw: raw}, nil
}

// NewEnumGrammar creates a closed-set string enumeration grammar.
func NewEnumGrammar(choices []string) (*Grammar, error) {
	if len(choices) == 0 {
		return nil, &Error{Op: "NewEnumGrammar", Status: StatusInvalidArg}
	}
	raw := (*C.asmie_grammar_t)(C.calloc(1, C.sizeof_asmie_grammar_t))
	if raw == nil {
		return nil, &Error{Op: "calloc(asmie_grammar_t)", Status: StatusOOM}
	}
	ptrSize := unsafe.Sizeof((*C.char)(nil))
	arr := (**C.char)(C.calloc(C.size_t(len(choices)), C.size_t(ptrSize)))
	if arr == nil {
		C.free(unsafe.Pointer(raw))
		return nil, &Error{Op: "calloc(enum_choices)", Status: StatusOOM}
	}
	cStrs := make([]*C.char, len(choices))
	arrSlice := unsafe.Slice(arr, len(choices))
	for i, s := range choices {
		cs := C.CString(s)
		cStrs[i] = cs
		arrSlice[i] = cs
	}
	if err := checkStatus(
		C.asmie_go_grammar_init_enum(raw, arr, C.uint32_t(len(choices))),
		"asmie_grammar_init_enum",
	); err != nil {
		for _, cs := range cStrs {
			C.free(unsafe.Pointer(cs))
		}
		C.free(unsafe.Pointer(arr))
		C.free(unsafe.Pointer(raw))
		return nil, err
	}
	return &Grammar{raw: raw, cChoices: cStrs, cPtrArr: arr}, nil
}

// Reset resets the grammar FSM back to its initial state.
func (g *Grammar) Reset() {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.raw != nil {
		C.asmie_grammar_reset(g.raw)
	}
}

// Complete reports whether the grammar reached a valid accepting state.
func (g *Grammar) Complete() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.raw != nil && g.raw.complete != 0
}

// Failed reports whether the emitted token stream diverged from the grammar.
func (g *Grammar) Failed() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.raw != nil && g.raw.failed != 0
}

// Close releases C memory owned by the Grammar. Safe to call multiple times.
func (g *Grammar) Close() error {
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, cs := range g.cChoices {
		C.free(unsafe.Pointer(cs))
	}
	g.cChoices = nil
	if g.cPtrArr != nil {
		C.free(unsafe.Pointer(g.cPtrArr))
		g.cPtrArr = nil
	}
	if g.raw != nil {
		C.free(unsafe.Pointer(g.raw))
		g.raw = nil
	}
	return nil
}

// ============================================================================
// Model Loading, Metadata, Tokenizer & Export
// ============================================================================

// LoadOptions configures model loading and SHA-256 verification.
type LoadOptions struct {
	Format            Format
	UseMmap           *bool
	StreamLayers      bool
	VerifyCRC         bool
	VerifySHA256      bool
	ExpectedSHA256    *[32]byte
	ExpectedSHA256Hex string
	ConfigJSONPath    string
	TokenizerPath     string
}

func (o LoadOptions) toC() (C.asmie_load_options_t, func(), error) {
	raw := C.asmie_load_default_options()
	if o.Format != FormatAuto {
		raw.format = C.asmie_format_t(o.Format)
	}
	if o.UseMmap != nil {
		if *o.UseMmap {
			raw.use_mmap = 1
		} else {
			raw.use_mmap = 0
		}
	}
	if o.StreamLayers {
		raw.stream_layers = 1
	}
	if o.VerifyCRC {
		raw.verify_crc = 1
	}
	if o.VerifySHA256 {
		raw.verify_sha256 = 1
	}
	if o.ExpectedSHA256Hex != "" {
		b, err := hex.DecodeString(strings.TrimSpace(o.ExpectedSHA256Hex))
		if err != nil || len(b) != 32 {
			return raw, func() {}, &Error{Op: "parse_sha256_hex", Status: StatusInvalidArg}
		}
		raw.verify_sha256 = 1
		for i := 0; i < 32; i++ {
			raw.expected_sha256[i] = C.uint8_t(b[i])
		}
	} else if o.ExpectedSHA256 != nil {
		raw.verify_sha256 = 1
		for i := 0; i < 32; i++ {
			raw.expected_sha256[i] = C.uint8_t(o.ExpectedSHA256[i])
		}
	}

	var allocs []unsafe.Pointer
	if o.ConfigJSONPath != "" {
		cs := C.CString(o.ConfigJSONPath)
		allocs = append(allocs, unsafe.Pointer(cs))
		raw.config_json_path = cs
	}
	if o.TokenizerPath != "" {
		cs := C.CString(o.TokenizerPath)
		allocs = append(allocs, unsafe.Pointer(cs))
		raw.tokenizer_path = cs
	}
	cleanup := func() {
		for _, p := range allocs {
			C.free(p)
		}
	}
	return raw, cleanup, nil
}

// ModelConfig exposes immutable hyperparameters of a loaded Model.
type ModelConfig struct {
	Arch             uint32
	NormType         uint32
	ActType          uint32
	RopeMode         uint32
	WeightDtype      Dtype
	Flags            uint32
	VocabSize        uint32
	HiddenSize       uint32
	IntermediateSize uint32
	NLayers          uint32
	NHeads           uint32
	NKVHeads         uint32
	HeadDim          uint32
	MaxSeqLen        uint32
	RopeFreqBase     float32
	NormEps          float32
	NExperts         uint32
	NExpertsUsed     uint32
}

// MemoryBudget reports exact deterministic peak RAM required before context creation.
type MemoryBudget struct {
	ActivationPeakBytes uint64
	KVCacheBytes        uint64
	LUTScratchBytes     uint64
	StreamBufBytes      uint64
	SamplerBytes        uint64
	TotalRAMBytes       uint64
}

// Model is an immutable handle to a loaded ASMIE model.
// Multiple concurrent Context instances may safely share one loaded Model.
type Model struct {
	mu     sync.Mutex
	raw    *C.asmie_model_t
	memBuf unsafe.Pointer // Non-nil when loaded via LoadMemory
}

// LoadModelFile loads a model (.asmie, .gguf, .safetensors, .onnx, .bin) from disk.
func LoadModelFile(path string, opts *LoadOptions) (*Model, error) {
	if path == "" {
		return nil, &Error{Op: "LoadModelFile", Status: StatusInvalidArg}
	}
	var lo LoadOptions
	if opts != nil {
		lo = *opts
	}
	cOpts, cleanup, err := lo.toC()
	if err != nil {
		return nil, err
	}
	defer cleanup()

	raw := (*C.asmie_model_t)(C.calloc(1, C.sizeof_asmie_model_t))
	if raw == nil {
		return nil, &Error{Op: "calloc(asmie_model_t)", Status: StatusOOM}
	}
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	if err := checkStatus(C.asmie_model_load_file(raw, cPath, &cOpts), "asmie_model_load_file"); err != nil {
		C.free(unsafe.Pointer(raw))
		return nil, err
	}
	return &Model{raw: raw}, nil
}

// LoadModelMemory loads a model from an in-memory byte slice (copied to C memory for GC safety).
func LoadModelMemory(data []byte, opts *LoadOptions) (*Model, error) {
	if len(data) == 0 {
		return nil, &Error{Op: "LoadModelMemory", Status: StatusInvalidArg}
	}
	var lo LoadOptions
	if opts != nil {
		lo = *opts
	}
	cOpts, cleanup, err := lo.toC()
	if err != nil {
		return nil, err
	}
	defer cleanup()

	cBuf := C.CBytes(data)
	var io C.asmie_io_t
	flags := C.uint32_t(C.ASMIE_IO_FLAG_READONLY | C.ASMIE_IO_FLAG_XIP)
	if err := checkStatus(
		C.asmie_io_from_memory(&io, cBuf, C.size_t(len(data)), flags),
		"asmie_io_from_memory",
	); err != nil {
		C.free(cBuf)
		return nil, err
	}

	raw := (*C.asmie_model_t)(C.calloc(1, C.sizeof_asmie_model_t))
	if raw == nil {
		C.free(cBuf)
		return nil, &Error{Op: "calloc(asmie_model_t)", Status: StatusOOM}
	}
	if err := checkStatus(C.asmie_model_load_io(raw, &io, &cOpts), "asmie_model_load_io"); err != nil {
		C.free(unsafe.Pointer(raw))
		C.free(cBuf)
		return nil, err
	}
	return &Model{raw: raw, memBuf: cBuf}, nil
}

// Close releases all native resources associated with the Model.
// All Context instances created from this Model must be closed first.
func (m *Model) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.raw != nil {
		C.asmie_model_free(m.raw)
		C.free(unsafe.Pointer(m.raw))
		m.raw = nil
	}
	if m.memBuf != nil {
		C.free(m.memBuf)
		m.memBuf = nil
	}
	return nil
}

func (m *Model) ensureLoaded() error {
	if m == nil || m.raw == nil {
		return &Error{Op: "Model", Status: StatusState}
	}
	return nil
}

// Config returns the model's hyperparameter configuration.
func (m *Model) Config() (ModelConfig, error) {
	if err := m.ensureLoaded(); err != nil {
		return ModelConfig{}, err
	}
	c := m.raw.cfg
	return ModelConfig{
		Arch:             uint32(c.arch),
		NormType:         uint32(c.norm_type),
		ActType:          uint32(c.act_type),
		RopeMode:         uint32(c.rope_mode),
		WeightDtype:      Dtype(c.weight_dtype),
		Flags:            uint32(c.flags),
		VocabSize:        uint32(c.vocab_size),
		HiddenSize:       uint32(c.hidden_size),
		IntermediateSize: uint32(c.intermediate_size),
		NLayers:          uint32(c.n_layers),
		NHeads:           uint32(c.n_heads),
		NKVHeads:         uint32(c.n_kv_heads),
		HeadDim:          uint32(c.head_dim),
		MaxSeqLen:        uint32(c.max_seq_len),
		RopeFreqBase:     float32(c.rope_freq_base),
		NormEps:          float32(c.norm_eps),
		NExperts:         uint32(c.n_experts),
		NExpertsUsed:     uint32(c.n_experts_used),
	}, nil
}

// Format returns the detected source format of the loaded model.
func (m *Model) Format() (Format, error) {
	if err := m.ensureLoaded(); err != nil {
		return FormatAuto, err
	}
	return Format(m.raw.format_id), nil
}

// SHA256 computes the SHA-256 digest over the model's backing IO stream.
func (m *Model) SHA256() ([32]byte, error) {
	var out [32]byte
	if err := m.ensureLoaded(); err != nil {
		return out, err
	}
	st := C.asmie_io_sha256(&m.raw.io, 0, m.raw.io.size, (*C.uint8_t)(unsafe.Pointer(&out[0])))
	if err := checkStatus(st, "asmie_io_sha256"); err != nil {
		return out, err
	}
	return out, nil
}

// SHA256Hex returns the 64-character hex SHA-256 digest of the backing model.
func (m *Model) SHA256Hex() (string, error) {
	d, err := m.SHA256()
	if err != nil {
		return "", err
	}
	return hex.EncodeToString(d[:]), nil
}

// EstimateMemory computes the deterministic peak RAM budget for the given ContextParams.
func (m *Model) EstimateMemory(params *ContextParams) (MemoryBudget, error) {
	if err := m.ensureLoaded(); err != nil {
		return MemoryBudget{}, err
	}
	var cp ContextParams
	if params != nil {
		cp = *params
	}
	cParams := cp.toC()
	var b C.asmie_memory_budget_t
	if err := checkStatus(
		C.asmie_ctx_estimate_memory(m.raw, &cParams, &b),
		"asmie_ctx_estimate_memory",
	); err != nil {
		return MemoryBudget{}, err
	}
	return MemoryBudget{
		ActivationPeakBytes: uint64(b.activation_peak_bytes),
		KVCacheBytes:        uint64(b.kv_cache_bytes),
		LUTScratchBytes:     uint64(b.lut_scratch_bytes),
		StreamBufBytes:      uint64(b.stream_buf_bytes),
		SamplerBytes:        uint64(b.sampler_bytes),
		TotalRAMBytes:       uint64(b.total_ram_bytes),
	}, nil
}

// Tokenize converts UTF-8 text into model token IDs.
func (m *Model) Tokenize(text string, addBOS bool) ([]int32, error) {
	if err := m.ensureLoaded(); err != nil {
		return nil, err
	}
	cText := C.CString(text)
	defer C.free(unsafe.Pointer(cText))

	capacity := len(text) + 16
	if capacity < 64 {
		capacity = 64
	}
	for attempt := 0; attempt < 4; attempt++ {
		ids := make([]int32, capacity)
		var outCount C.size_t
		st := C.asmie_tokenize(
			&m.raw.tokenizer,
			cText,
			C.size_t(len(text)),
			(*C.int32_t)(unsafe.Pointer(&ids[0])),
			C.size_t(len(ids)),
			&outCount,
			C.bool(addBOS),
		)
		if st == C.ASMIE_OK {
			return ids[:int(outCount)], nil
		}
		if st != C.ASMIE_ERR_BOUNDS && st != C.ASMIE_ERR_OOM {
			return nil, checkStatus(st, "asmie_tokenize")
		}
		if int(outCount) > capacity {
			capacity = int(outCount) + 16
		} else {
			capacity = capacity*2 + 32
		}
	}
	return nil, &Error{Op: "asmie_tokenize", Status: StatusBounds}
}

// Detokenize decodes a single token ID into its UTF-8 string piece.
func (m *Model) Detokenize(tokenID int32) (string, error) {
	if err := m.ensureLoaded(); err != nil {
		return "", err
	}
	buf := make([]byte, 256)
	var outLen C.size_t
	st := C.asmie_detokenize(
		&m.raw.tokenizer,
		C.int32_t(tokenID),
		(*C.char)(unsafe.Pointer(&buf[0])),
		C.size_t(len(buf)),
		&outLen,
	)
	if st == C.ASMIE_OK {
		return string(buf[:int(outLen)]), nil
	}
	if st == C.ASMIE_ERR_BOUNDS && int(outLen) > len(buf) {
		buf = make([]byte, int(outLen)+1)
		st = C.asmie_detokenize(
			&m.raw.tokenizer,
			C.int32_t(tokenID),
			(*C.char)(unsafe.Pointer(&buf[0])),
			C.size_t(len(buf)),
			&outLen,
		)
		if st == C.ASMIE_OK {
			return string(buf[:int(outLen)]), nil
		}
	}
	return "", checkStatus(st, "asmie_detokenize")
}

// ExportASMIE exports the loaded model into an XIP-ready .asmie v1 container.
func (m *Model) ExportASMIE(outPath string, tensorAlign uint32, flags uint32) error {
	if err := m.ensureLoaded(); err != nil {
		return err
	}
	if outPath == "" {
		return &Error{Op: "ExportASMIE", Status: StatusInvalidArg}
	}
	if tensorAlign == 0 {
		tensorAlign = 64
	}
	cOut := C.CString(outPath)
	defer C.free(unsafe.Pointer(cOut))
	return checkStatus(
		C.asmie_native_export_file(m.raw, cOut, C.uint32_t(tensorAlign), C.uint32_t(flags)),
		"asmie_native_export_file",
	)
}

// ============================================================================
// Execution Context, Generation, Profiler & Zeroization
// ============================================================================

// ContextParams configures an inference Context.
type ContextParams struct {
	MaxSeqLen      uint32
	MaxBatchTokens uint32
	NThreads       uint32
	KVSinkLen      uint32
	KVDtype        Dtype
	ISAForceMask   uint64
	EnableFusedOps *bool
	StreamBufBytes uint32
	SpecMode       SpecMode
	SpecDraftK     uint32
	SpecDraftLayer uint32
	SpecDraftModel *Model
	ZeroizeOnFree      bool
	Profile            bool
	TurboQuantKV       bool
	AdaptiveTurboQuant bool
	RepackWeights      bool
	FastTokenizer      bool
	FlashAttnV2        bool
}

func (p ContextParams) toC() C.asmie_ctx_params_t {
	raw := C.asmie_ctx_default_params()
	if p.MaxSeqLen > 0 {
		raw.max_seq_len = C.uint32_t(p.MaxSeqLen)
	}
	if p.MaxBatchTokens > 0 {
		raw.max_batch_tokens = C.uint32_t(p.MaxBatchTokens)
	}
	if p.NThreads > 0 {
		raw.n_threads = C.uint32_t(p.NThreads)
	}
	if p.KVSinkLen > 0 {
		raw.kv_sink_len = C.uint32_t(p.KVSinkLen)
	}
	raw.kv_dtype = C.asmie_dtype_t(p.KVDtype)
	raw.isa_force_mask = C.uint64_t(p.ISAForceMask)
	if p.EnableFusedOps != nil {
		if *p.EnableFusedOps {
			raw.enable_fused_ops = 1
		} else {
			raw.enable_fused_ops = 0
		}
	}
	if p.StreamBufBytes > 0 {
		raw.stream_buf_bytes = C.uint32_t(p.StreamBufBytes)
	}
	if p.SpecMode != SpecNone {
		raw.spec.mode = C.asmie_spec_mode_t(p.SpecMode)
		if p.SpecDraftK > 0 {
			raw.spec.draft_k = C.uint32_t(p.SpecDraftK)
		}
		raw.spec.draft_exit_layer = C.uint32_t(p.SpecDraftLayer)
		if p.SpecDraftModel != nil && p.SpecDraftModel.raw != nil {
			raw.spec.draft_model = p.SpecDraftModel.raw
		}
	}
	if p.ZeroizeOnFree {
		raw.flags |= C.ASMIE_CTX_FLAG_ZEROIZE_ON_FREE
	}
	if p.Profile {
		raw.flags |= C.ASMIE_CTX_FLAG_PROFILE
	}
	if p.TurboQuantKV {
		raw.flags |= C.ASMIE_CTX_FLAG_TURBOQUANT_KV
	}
	if p.AdaptiveTurboQuant {
		raw.flags |= C.ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT
	}
	if p.RepackWeights {
		raw.flags |= C.ASMIE_CTX_FLAG_REPACK_WEIGHTS
	}
	if p.FastTokenizer {
		raw.flags |= C.ASMIE_CTX_FLAG_FAST_TOKENIZER
	}
	if p.FlashAttnV2 {
		raw.flags |= C.ASMIE_CTX_FLAG_FLASH_ATTN_V2
	}
	return raw
}

// PerfStats mirrors C asmie_perf_stats_t.
type PerfStats struct {
	PromptTokens  uint64
	EvalTokens    uint64
	PromptTimeNS  uint64
	EvalTimeNS    uint64
	BytesStreamed uint64
	PeakRAMBytes  uint64
	SpecDrafted   uint64
	SpecAccepted  uint64
}

// OpProfileEntry mirrors C asmie_op_profile_entry_t.
type OpProfileEntry struct {
	Calls  uint64
	NS     uint64
	Cycles uint64
}

// OpProfile mirrors C asmie_op_profile_t.
type OpProfile struct {
	Norm           OpProfileEntry
	QKV            OpProfileEntry
	RoPE           OpProfileEntry
	Attn           OpProfileEntry
	FFN            OpProfileEntry
	LMHead         OpProfileEntry
	Sample         OpProfileEntry
	Other          OpProfileEntry
	TokensProfiled uint64
}

func toOpEntry(e C.asmie_op_profile_entry_t) OpProfileEntry {
	return OpProfileEntry{
		Calls:  uint64(e.calls),
		NS:     uint64(e.ns),
		Cycles: uint64(e.cycles),
	}
}

// TokenCallback receives each generated token. Return false to stop early.
type TokenCallback func(tokenID int32, piece string) bool

// GenParams configures sampling, constrained decoding, and streaming.
type GenParams struct {
	MaxNewTokens    uint32
	StopTokenID     int32
	UseStopTokenID  bool
	Temperature     *float32
	TopK            *uint32
	TopP            *float32
	MinP            *float32
	RepeatPenalty   *float32
	RepeatLastN     *uint32
	FreqPenalty     float32
	PresencePenalty float32
	Seed            *uint64
	Grammar         *Grammar
	OnToken         TokenCallback
}

func (g GenParams) toC(model *Model) C.asmie_gen_params_t {
	raw := C.asmie_gen_default_params()
	if g.MaxNewTokens > 0 {
		raw.max_new_tokens = C.uint32_t(g.MaxNewTokens)
	}
	if g.UseStopTokenID {
		raw.stop_token_id = C.int32_t(g.StopTokenID)
	}
	if g.Temperature != nil {
		raw.sampler.temperature = C.float(*g.Temperature)
	}
	if g.TopK != nil {
		raw.sampler.top_k = C.uint32_t(*g.TopK)
	}
	if g.TopP != nil {
		raw.sampler.top_p = C.float(*g.TopP)
	}
	if g.MinP != nil {
		raw.sampler.min_p = C.float(*g.MinP)
	}
	if g.RepeatPenalty != nil {
		raw.sampler.repeat_penalty = C.float(*g.RepeatPenalty)
	}
	if g.RepeatLastN != nil {
		raw.sampler.repeat_last_n = C.uint32_t(*g.RepeatLastN)
	}
	raw.sampler.freq_penalty = C.float(g.FreqPenalty)
	raw.sampler.presence_penalty = C.float(g.PresencePenalty)
	if g.Seed != nil {
		raw.sampler.seed = C.uint64_t(*g.Seed)
	}
	if g.Grammar != nil && g.Grammar.raw != nil && model != nil && model.raw != nil {
		raw.sampler.grammar = g.Grammar.raw
		raw.sampler.grammar_tok = &model.raw.tokenizer
	}
	return raw
}

// Context is an independent mutable inference execution context backed by an
// immutable Model. A Context is not safe for simultaneous calls from multiple
// goroutines; create one Context per goroutine sharing the same *Model.
type Context struct {
	mu    sync.Mutex
	raw   *C.asmie_ctx_t
	model *Model
}

// NewContext allocates and initializes a hosted ASMIE inference context.
func NewContext(model *Model, params *ContextParams) (*Context, error) {
	if err := model.ensureLoaded(); err != nil {
		return nil, err
	}
	var cp ContextParams
	if params != nil {
		cp = *params
	}
	cParams := cp.toC()
	var raw *C.asmie_ctx_t
	if err := checkStatus(C.asmie_ctx_create(&raw, model.raw, &cParams), "asmie_ctx_create"); err != nil {
		return nil, err
	}
	return &Context{raw: raw, model: model}, nil
}

// Close destroys the Context and frees native memory. Safe to call multiple times.
func (c *Context) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.raw != nil {
		C.asmie_ctx_destroy(c.raw)
		c.raw = nil
	}
	c.model = nil
	return nil
}

func (c *Context) ensureValid() error {
	if c == nil || c.raw == nil {
		return &Error{Op: "Context", Status: StatusState}
	}
	return nil
}

// ResetKV resets the KV cache and SSM recurrent state to position 0.
func (c *Context) ResetKV() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return err
	}
	C.asmie_ctx_reset_kv(c.raw)
	return nil
}

// Zeroize securely scrubs activation RAM, KV cache, and logits with asmie_secure_zero.
func (c *Context) Zeroize() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return err
	}
	C.asmie_ctx_zeroize(c.raw)
	return nil
}

// BackendName returns the active assembly microkernel backend label.
func (c *Context) BackendName() (string, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return "", err
	}
	if c.raw.kops.backend_name == nil {
		return "unknown", nil
	}
	return C.GoString(c.raw.kops.backend_name), nil
}

// ActiveISA returns the active ISA bitmask dispatched for this context.
func (c *Context) ActiveISA() (uint64, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return 0, err
	}
	return uint64(c.raw.kops.active_isa), nil
}

// PerfStats returns cumulative prefill, decode, memory, and speculative metrics.
func (c *Context) PerfStats() (PerfStats, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return PerfStats{}, err
	}
	p := c.raw.perf
	return PerfStats{
		PromptTokens:  uint64(p.prompt_tokens),
		EvalTokens:    uint64(p.eval_tokens),
		PromptTimeNS:  uint64(p.prompt_time_ns),
		EvalTimeNS:    uint64(p.eval_time_ns),
		BytesStreamed: uint64(p.bytes_streamed),
		PeakRAMBytes:  uint64(p.peak_ram_bytes),
		SpecDrafted:   uint64(p.spec_drafted),
		SpecAccepted:  uint64(p.spec_accepted),
	}, nil
}

// OpProfile returns per-operation nanosecond and cycle profiler counters.
func (c *Context) OpProfile() (OpProfile, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return OpProfile{}, err
	}
	var prof C.asmie_op_profile_t
	if err := checkStatus(C.asmie_ctx_get_profile(c.raw, &prof), "asmie_ctx_get_profile"); err != nil {
		return OpProfile{}, err
	}
	return OpProfile{
		Norm:           toOpEntry(prof.norm),
		QKV:            toOpEntry(prof.qkv),
		RoPE:           toOpEntry(prof.rope),
		Attn:           toOpEntry(prof.attn),
		FFN:            toOpEntry(prof.ffn),
		LMHead:         toOpEntry(prof.lm_head),
		Sample:         toOpEntry(prof.sample),
		Other:          toOpEntry(prof.other),
		TokensProfiled: uint64(prof.tokens_profiled),
	}, nil
}

// ResetProfile zeros all per-op profiler counters on the context.
func (c *Context) ResetProfile() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return err
	}
	C.asmie_ctx_reset_profile(c.raw)
	return nil
}

// Embedding copies the L2-normalized post-final-norm hidden state from the most
// recent EvalToken or EvalBatch forward pass.
func (c *Context) Embedding() ([]float32, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return nil, err
	}
	dim := uint32(c.model.raw.cfg.hidden_size)
	if dim == 0 {
		return nil, &Error{Op: "asmie_ctx_get_embedding", Status: StatusState}
	}
	out := make([]float32, int(dim))
	var outDim C.uint32_t
	if err := checkStatus(
		C.asmie_ctx_get_embedding(
			c.raw,
			(*C.float)(unsafe.Pointer(&out[0])),
			C.uint32_t(dim),
			&outDim,
		),
		"asmie_ctx_get_embedding",
	); err != nil {
		return nil, err
	}
	return out[:int(outDim)], nil
}

// EvalToken runs a single-token decode forward pass and returns a copied float32 logit vector.
func (c *Context) EvalToken(tokenID int32, pos uint32) ([]float32, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return nil, err
	}
	var logitsPtr *C.float
	if err := checkStatus(
		C.asmie_eval_token(c.raw, C.int32_t(tokenID), C.uint32_t(pos), &logitsPtr),
		"asmie_eval_token",
	); err != nil {
		return nil, err
	}
	vocab := int(c.model.raw.cfg.vocab_size)
	out := make([]float32, vocab)
	if logitsPtr != nil && vocab > 0 {
		src := unsafe.Slice((*float32)(unsafe.Pointer(logitsPtr)), vocab)
		copy(out, src)
	}
	return out, nil
}

// EvalBatch runs a multi-token prefill forward pass and returns the final token's logits.
func (c *Context) EvalBatch(tokens []int32, pos0 uint32) ([]float32, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return nil, err
	}
	if len(tokens) == 0 {
		return nil, &Error{Op: "EvalBatch", Status: StatusInvalidArg}
	}
	var logitsPtr *C.float
	if err := checkStatus(
		C.asmie_eval_batch(
			c.raw,
			(*C.int32_t)(unsafe.Pointer(&tokens[0])),
			C.uint32_t(len(tokens)),
			C.uint32_t(pos0),
			&logitsPtr,
		),
		"asmie_eval_batch",
	); err != nil {
		return nil, err
	}
	vocab := int(c.model.raw.cfg.vocab_size)
	out := make([]float32, vocab)
	if logitsPtr != nil && vocab > 0 {
		src := unsafe.Slice((*float32)(unsafe.Pointer(logitsPtr)), vocab)
		copy(out, src)
	}
	return out, nil
}

// GenerateTokens runs token-ID-to-token-ID generation with optional streaming callback.
func (c *Context) GenerateTokens(promptTokens []int32, params *GenParams) ([]int32, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return nil, err
	}
	var gp GenParams
	if params != nil {
		gp = *params
	}
	cParams := gp.toC(c.model)
	if cParams.max_new_tokens == 0 {
		return nil, nil
	}

	var handleVal C.uintptr_t
	if gp.OnToken != nil {
		h := cgo.NewHandle(gp.OnToken)
		defer h.Delete()
		handleVal = C.uintptr_t(h)
	}

	out := make([]int32, int(cParams.max_new_tokens))
	var nGen C.uint32_t
	var promptPtr *C.int32_t
	var dummy C.int32_t
	if len(promptTokens) > 0 {
		promptPtr = (*C.int32_t)(unsafe.Pointer(&promptTokens[0]))
	} else {
		promptPtr = &dummy
	}

	if err := checkStatus(
		C.asmie_go_generate_tokens(
			c.raw,
			promptPtr,
			C.uint32_t(len(promptTokens)),
			&cParams,
			(*C.int32_t)(unsafe.Pointer(&out[0])),
			&nGen,
			handleVal,
		),
		"asmie_generate_tokens",
	); err != nil {
		return nil, err
	}
	return out[:int(nGen)], nil
}

// GenerateText runs text-to-text generation, returning the concatenated generated string.
func (c *Context) GenerateText(prompt string, params *GenParams) (string, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return "", err
	}
	var gp GenParams
	if params != nil {
		gp = *params
	}
	cParams := gp.toC(c.model)
	if cParams.max_new_tokens == 0 {
		return "", nil
	}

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

	cPrompt := C.CString(prompt)
	defer C.free(unsafe.Pointer(cPrompt))

	if err := checkStatus(
		C.asmie_go_generate_text(
			c.raw,
			cPrompt,
			C.size_t(len(prompt)),
			&cParams,
			C.uintptr_t(h),
		),
		"asmie_generate_text",
	); err != nil {
		return "", err
	}
	return sb.String(), nil
}

// Helper constructors for optional scalar pointer fields in GenParams/ContextParams.
func Float32Ptr(v float32) *float32 { return &v }
func Uint32Ptr(v uint32) *uint32    { return &v }
func Uint64Ptr(v uint64) *uint64    { return &v }
func BoolPtr(v bool) *bool          { return &v }

// ErrClosed is returned if an operation is attempted on a closed handle.
var ErrClosed = errors.New("asmie: handle closed")
