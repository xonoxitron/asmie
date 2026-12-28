package asmie

/*
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "asmie/asmie.h"

extern int asmieGoTokenCallback(uintptr_t handle_val, int32_t token_id,
                                char *piece, size_t piece_len);

static int asmie_go_accel_token_trampoline(int32_t token_id, const char *piece,
                                           size_t piece_len, void *user_ctx) {
    if (!user_ctx) {
        return 0;
    }
    uintptr_t handle_val = *(const uintptr_t *)user_ctx;
    return asmieGoTokenCallback(handle_val, token_id, (char *)piece, piece_len);
}

static asmie_status_t asmie_go_generate_speculative_tree(
    asmie_ctx_t *ctx,
    const int32_t *prompt,
    size_t n_prompt,
    uint32_t max_new_tokens,
    const asmie_spec_tree_cfg_t *tcfg,
    const asmie_sampler_config_t *scfg,
    uintptr_t handle_val,
    asmie_spec_stats_t *stats) {
    uintptr_t local_handle = handle_val;
    asmie_token_cb cb = (local_handle != 0) ? asmie_go_accel_token_trampoline : NULL;
    void *uctx = (local_handle != 0) ? (void *)&local_handle : NULL;
    return asmie_generate_speculative_tree(ctx, prompt, n_prompt, max_new_tokens,
                                           tcfg, scfg, cb, uctx, stats);
}
*/
import "C"

import (
	"runtime/cgo"
	"strings"
	"sync"
	"unsafe"
)

// v0.5.0 Acceleration ABI constants matching include/asmie/asmie_accel.h.
const (
	GrammarV5JSON       uint32 = C.ASMIE_GRAMMAR_V5_JSON
	GrammarV5Enum       uint32 = C.ASMIE_GRAMMAR_V5_ENUM
	GrammarV5JSONSchema uint32 = C.ASMIE_GRAMMAR_V5_JSON_SCHEMA
	GrammarV5GBNF       uint32 = C.ASMIE_GRAMMAR_V5_GBNF

	SpecTreeFlagUseSAM       uint32 = C.ASMIE_SPEC_TREE_FLAG_USE_SAM
	SpecTreeFlagUseLayerSkip uint32 = C.ASMIE_SPEC_TREE_FLAG_USE_LAYERSKIP
	SpecTreeFlagUseTree      uint32 = C.ASMIE_SPEC_TREE_FLAG_USE_TREE

	AdaptiveKVFlagQJLResidual uint32 = C.ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL
	AdaptiveKVFlagH2OEvict    uint32 = C.ASMIE_ADAPTIVE_KV_FLAG_H2O_EVICT

	SamplerExtFlagTopNSigma  uint32 = C.ASMIE_SAMPLER_EXT_FLAG_TOP_NSIGMA
	SamplerExtFlagDRY        uint32 = C.ASMIE_SAMPLER_EXT_FLAG_DRY
	SamplerExtFlagXTC        uint32 = C.ASMIE_SAMPLER_EXT_FLAG_XTC
	SamplerExtFlagDynaTemp   uint32 = C.ASMIE_SAMPLER_EXT_FLAG_DYNATEMP
	SamplerExtFlagMirostatV2 uint32 = C.ASMIE_SAMPLER_EXT_FLAG_MIROSTAT_V2
	SamplerExtFlagDoLa       uint32 = C.ASMIE_SAMPLER_EXT_FLAG_DOLA

	RepackAuto   uint32 = C.ASMIE_REPACK_AUTO
	RepackQ4_0R4 uint32 = C.ASMIE_REPACK_Q4_0_R4
	RepackQ4_0R8 uint32 = C.ASMIE_REPACK_Q4_0_R8
	RepackQ4_KR4 uint32 = C.ASMIE_REPACK_Q4_K_R4
	RepackQ8_0R8 uint32 = C.ASMIE_REPACK_Q8_0_R8
	RepackQ4_KR8 uint32 = C.ASMIE_REPACK_Q4_K_R8
)

// AccelBackendName returns the active v0.5.0 acceleration backend label.
func AccelBackendName() string {
	p := C.asmie_accel_backend_name()
	if p == nil {
		return "unknown"
	}
	return C.GoString(p)
}

// ============================================================================
// 1. Adaptive Mixed-Bit TurboQuant KV + QJL & Weight Repacking
// ============================================================================

// TurboQuantPackedBytesNBits returns exact packed byte length for bits in {2,3,4}.
func TurboQuantPackedBytesNBits(d, bits, flags uint32) uint32 {
	return uint32(C.asmie_turboquant_packed_bytes_nbits(C.uint32_t(d), C.uint32_t(bits), C.uint32_t(flags)))
}

// TurboQuantPackNBits packs a pre-rotated FP32 KV vector at 2/3/4 bits (+ optional QJL).
func TurboQuantPackNBits(srcRotated []float32, bits, flags uint32) ([]byte, error) {
	if len(srcRotated) == 0 {
		return nil, &Error{Op: "asmie_turboquant_pack_nbits", Status: StatusInvalidArg}
	}
	d := uint32(len(srcRotated))
	need := TurboQuantPackedBytesNBits(d, bits, flags)
	if need == 0 {
		return nil, &Error{Op: "asmie_turboquant_pack_nbits", Status: StatusInvalidArg}
	}
	dst := make([]byte, int(need))
	if err := checkStatus(
		C.asmie_turboquant_pack_nbits(
			(*C.uint8_t)(unsafe.Pointer(&dst[0])),
			(*C.float)(unsafe.Pointer(&srcRotated[0])),
			C.uint32_t(d),
			C.uint32_t(bits),
			C.uint32_t(flags),
		),
		"asmie_turboquant_pack_nbits",
	); err != nil {
		return nil, err
	}
	return dst, nil
}

// TurboQuantDotNBits computes inner product directly over 2/3/4-bit packed codes.
func TurboQuantDotNBits(qRotated []float32, kPacked []byte, bits, flags uint32) (float32, error) {
	if len(qRotated) == 0 || len(kPacked) == 0 {
		return 0, &Error{Op: "asmie_turboquant_dot_nbits", Status: StatusInvalidArg}
	}
	var out C.float
	if err := checkStatus(
		C.asmie_turboquant_dot_nbits(
			&out,
			(*C.float)(unsafe.Pointer(&qRotated[0])),
			(*C.uint8_t)(unsafe.Pointer(&kPacked[0])),
			C.uint32_t(len(qRotated)),
			C.uint32_t(bits),
			C.uint32_t(flags),
		),
		"asmie_turboquant_dot_nbits",
	); err != nil {
		return 0, err
	}
	return float32(out), nil
}

// RepackBytesRequired returns exact byte count for repacked weight panels.
func RepackBytesRequired(srcDtype Dtype, m, k int, layout uint32) int {
	return int(C.asmie_repack_bytes_required(
		C.asmie_dtype_t(srcDtype),
		C.size_t(m),
		C.size_t(k),
		C.asmie_repack_layout_t(layout),
	))
}

// ============================================================================
// 2. O(1) Hash/Trie Fast Tokenizer Index (TokIndex)
// ============================================================================

// TokIndex wraps an immutable C asmie_tok_index_t for fast 151K tokenization.
type TokIndex struct {
	mu  sync.Mutex
	raw *C.asmie_tok_index_t
}

// NewTokIndex builds an O(1) hash/trie index over a loaded Model's tokenizer.
func NewTokIndex(m *Model) (*TokIndex, error) {
	if err := m.ensureLoaded(); err != nil {
		return nil, err
	}
	var raw *C.asmie_tok_index_t
	if err := checkStatus(C.asmie_tok_index_create(&raw, &m.raw.tokenizer), "asmie_tok_index_create"); err != nil {
		return nil, err
	}
	return &TokIndex{raw: raw}, nil
}

// Close releases native resources held by TokIndex.
func (ti *TokIndex) Close() error {
	ti.mu.Lock()
	defer ti.mu.Unlock()
	if ti.raw != nil {
		C.asmie_tok_index_destroy(ti.raw)
		ti.raw = nil
	}
	return nil
}

// Tokenize encodes text using the fast index.
func (ti *TokIndex) Tokenize(text string, addBOS bool) ([]int32, error) {
	ti.mu.Lock()
	defer ti.mu.Unlock()
	if ti.raw == nil {
		return nil, &Error{Op: "TokIndex.Tokenize", Status: StatusState}
	}
	cText := C.CString(text)
	defer C.free(unsafe.Pointer(cText))
	capN := len(text) + 16
	if capN < 64 {
		capN = 64
	}
	for attempt := 0; attempt < 4; attempt++ {
		ids := make([]int32, capN)
		var outCount C.size_t
		st := C.asmie_tokenize_indexed(
			ti.raw,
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
			return nil, checkStatus(st, "asmie_tokenize_indexed")
		}
		capN = capN*2 + 32
	}
	return nil, &Error{Op: "asmie_tokenize_indexed", Status: StatusBounds}
}

// DetokenizeBatch decodes a slice of token IDs into UTF-8 text in one call.
func (ti *TokIndex) DetokenizeBatch(ids []int32) (string, error) {
	ti.mu.Lock()
	defer ti.mu.Unlock()
	if ti.raw == nil {
		return "", &Error{Op: "TokIndex.DetokenizeBatch", Status: StatusState}
	}
	if len(ids) == 0 {
		return "", nil
	}
	capN := len(ids)*16 + 64
	for attempt := 0; attempt < 4; attempt++ {
		buf := make([]byte, capN)
		var outLen C.size_t
		st := C.asmie_detokenize_batch(
			ti.raw,
			(*C.int32_t)(unsafe.Pointer(&ids[0])),
			C.size_t(len(ids)),
			(*C.char)(unsafe.Pointer(&buf[0])),
			C.size_t(len(buf)),
			&outLen,
		)
		if st == C.ASMIE_OK {
			return string(buf[:int(outLen)]), nil
		}
		if st != C.ASMIE_ERR_BOUNDS {
			return "", checkStatus(st, "asmie_detokenize_batch")
		}
		capN = capN*2 + 64
	}
	return "", &Error{Op: "asmie_detokenize_batch", Status: StatusBounds}
}

// ============================================================================
// 3. Precomputed Bitset Grammar Cache (GrammarCache)
// ============================================================================

// GrammarCache wraps an immutable C asmie_grammar_cache_t.
type GrammarCache struct {
	mu  sync.Mutex
	raw *C.asmie_grammar_cache_t
}

// NewJSONGrammarCache builds a precomputed RFC 8259 JSON bitset cache for Model.
func NewJSONGrammarCache(m *Model) (*GrammarCache, error) {
	if err := m.ensureLoaded(); err != nil {
		return nil, err
	}
	var raw *C.asmie_grammar_cache_t
	if err := checkStatus(
		C.asmie_grammar_cache_create(&raw, &m.raw.tokenizer, C.ASMIE_GRAMMAR_JSON, nil, 0),
		"asmie_grammar_cache_create",
	); err != nil {
		return nil, err
	}
	return &GrammarCache{raw: raw}, nil
}

// Close releases native resources held by GrammarCache.
func (gc *GrammarCache) Close() error {
	gc.mu.Lock()
	defer gc.mu.Unlock()
	if gc.raw != nil {
		C.asmie_grammar_cache_destroy(gc.raw)
		gc.raw = nil
	}
	return nil
}

// ============================================================================
// 4. Native Token-ID Radix Prefix Cache (RadixCache)
// ============================================================================

// RadixStats mirrors C asmie_radix_stats_t.
type RadixStats struct {
	ActiveEntries uint32
	UsedBytes     uint64
	Hits          uint64
	Misses        uint64
	Evictions     uint64
	TokensSaved   uint64
}

// RadixCache wraps a thread-safe native C token-ID prefix trie.
type RadixCache struct {
	mu  sync.Mutex
	raw *C.asmie_radix_cache_t
}

// NewRadixCache creates a native Token-ID Radix Prefix Cache with optional limits.
func NewRadixCache(maxEntries uint32, maxBytes uint64, minPrefixLen uint32) (*RadixCache, error) {
	cfg := C.asmie_radix_cfg_default()
	if maxEntries > 0 {
		cfg.max_entries = C.uint32_t(maxEntries)
	}
	if maxBytes > 0 {
		cfg.max_bytes = C.size_t(maxBytes)
	}
	if minPrefixLen > 0 {
		cfg.min_prefix_len = C.uint32_t(minPrefixLen)
	}
	var raw *C.asmie_radix_cache_t
	if err := checkStatus(C.asmie_radix_cache_create(&raw, &cfg), "asmie_radix_cache_create"); err != nil {
		return nil, err
	}
	return &RadixCache{raw: raw}, nil
}

// Close frees the RadixCache.
func (rc *RadixCache) Close() error {
	rc.mu.Lock()
	defer rc.mu.Unlock()
	if rc.raw != nil {
		C.asmie_radix_cache_destroy(rc.raw)
		rc.raw = nil
	}
	return nil
}

// Clear drops all cached prefixes.
func (rc *RadixCache) Clear() {
	rc.mu.Lock()
	defer rc.mu.Unlock()
	if rc.raw != nil {
		C.asmie_radix_cache_clear(rc.raw)
	}
}

// Insert snapshots ctx's KV state under the given token prefix.
func (rc *RadixCache) Insert(ctx *Context, tokens []int32) error {
	rc.mu.Lock()
	defer rc.mu.Unlock()
	if rc.raw == nil {
		return &Error{Op: "RadixCache.Insert", Status: StatusState}
	}
	ctx.mu.Lock()
	defer ctx.mu.Unlock()
	if err := ctx.ensureValid(); err != nil {
		return err
	}
	var ptr *C.int32_t
	if len(tokens) > 0 {
		ptr = (*C.int32_t)(unsafe.Pointer(&tokens[0]))
	}
	return checkStatus(C.asmie_radix_cache_insert(rc.raw, ctx.raw, ptr, C.size_t(len(tokens))), "asmie_radix_cache_insert")
}

// Stats queries RadixCache telemetry counters.
func (rc *RadixCache) Stats() (RadixStats, error) {
	rc.mu.Lock()
	defer rc.mu.Unlock()
	if rc.raw == nil {
		return RadixStats{}, &Error{Op: "RadixCache.Stats", Status: StatusState}
	}
	var st C.asmie_radix_stats_t
	if err := checkStatus(C.asmie_radix_cache_stats(rc.raw, &st), "asmie_radix_cache_stats"); err != nil {
		return RadixStats{}, err
	}
	return RadixStats{
		ActiveEntries: uint32(st.active_entries),
		UsedBytes:     uint64(st.used_bytes),
		Hits:          uint64(st.hits),
		Misses:        uint64(st.misses),
		Evictions:     uint64(st.evictions),
		TokensSaved:   uint64(st.tokens_saved),
	}, nil
}

// ============================================================================
// 5. Context v0.5.0 Attachments & Self-Speculative Tree Generation
// ============================================================================

// SetTokIndex attaches or detaches (nil) a fast TokIndex on Context.
func (c *Context) SetTokIndex(idx *TokIndex) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return err
	}
	var p *C.asmie_tok_index_t
	if idx != nil {
		p = idx.raw
	}
	return checkStatus(C.asmie_ctx_set_tok_index(c.raw, p), "asmie_ctx_set_tok_index")
}

// SetGrammarCache attaches or detaches (nil) a precomputed GrammarCache on Context.
func (c *Context) SetGrammarCache(gc *GrammarCache) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return err
	}
	var p *C.asmie_grammar_cache_t
	if gc != nil {
		p = gc.raw
	}
	return checkStatus(C.asmie_ctx_set_grammar_cache(c.raw, p), "asmie_ctx_set_grammar_cache")
}

// SamplerExt mirrors C asmie_sampler_ext_t.
type SamplerExt struct {
	Flags            uint32
	TopNSigma        float32
	DRYMultiplier    float32
	DRYBase          float32
	DRYAllowedLength uint32
	DRYPenaltyLastN  uint32
	XTCProbability   float32
	XTCThreshold     float32
	DynaTempRange    float32
	DynaTempExponent float32
	MirostatTau      float32
	MirostatEta      float32
	MirostatMu       float32
	DoLaEarlyLayer   uint32
	DoLaAlpha        float32
	DoLaBeta         float32
}

// SetSamplerExt attaches or clears (nil) v0.5 extended sampler parameters on Context.
func (c *Context) SetSamplerExt(ext *SamplerExt) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return err
	}
	if ext == nil {
		return checkStatus(C.asmie_ctx_set_sampler_ext(c.raw, nil), "asmie_ctx_set_sampler_ext")
	}
	raw := C.asmie_sampler_ext_default()
	raw.flags = C.uint32_t(ext.Flags)
	raw.top_nsigma = C.float(ext.TopNSigma)
	raw.dry_multiplier = C.float(ext.DRYMultiplier)
	if ext.DRYBase > 0 {
		raw.dry_base = C.float(ext.DRYBase)
	}
	if ext.DRYAllowedLength > 0 {
		raw.dry_allowed_length = C.uint32_t(ext.DRYAllowedLength)
	}
	raw.dry_penalty_last_n = C.uint32_t(ext.DRYPenaltyLastN)
	raw.xtc_probability = C.float(ext.XTCProbability)
	if ext.XTCThreshold > 0 {
		raw.xtc_threshold = C.float(ext.XTCThreshold)
	}
	raw.dynatemp_range = C.float(ext.DynaTempRange)
	if ext.DynaTempExponent > 0 {
		raw.dynatemp_exponent = C.float(ext.DynaTempExponent)
	}
	if ext.MirostatTau > 0 {
		raw.mirostat_tau = C.float(ext.MirostatTau)
	}
	if ext.MirostatEta > 0 {
		raw.mirostat_eta = C.float(ext.MirostatEta)
	}
	if ext.MirostatMu > 0 {
		raw.mirostat_mu = C.float(ext.MirostatMu)
	}
	raw.dola_early_layer = C.uint32_t(ext.DoLaEarlyLayer)
	if ext.DoLaAlpha > 0 {
		raw.dola_alpha = C.float(ext.DoLaAlpha)
	}
	if ext.DoLaBeta > 0 {
		raw.dola_beta = C.float(ext.DoLaBeta)
	}
	return checkStatus(C.asmie_ctx_set_sampler_ext(c.raw, &raw), "asmie_ctx_set_sampler_ext")
}

// GenerateSpeculativeTree runs lossless SAM + tree speculative decoding.
func (c *Context) GenerateSpeculativeTree(
	promptTokens []int32,
	maxNewTokens uint32,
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
	tcfg := C.asmie_spec_tree_cfg_default()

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
		C.asmie_go_generate_speculative_tree(
			c.raw,
			promptPtr,
			C.size_t(len(promptTokens)),
			C.uint32_t(maxNewTokens),
			&tcfg,
			&scfg,
			C.uintptr_t(h),
			&rawStats,
		),
		"asmie_generate_speculative_tree",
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
