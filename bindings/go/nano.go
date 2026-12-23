package asmie

/*
#include <stdlib.h>
#include <stdint.h>
#include "asmie/asmie_nano.h"
*/
import "C"

import (
	"sync"
	"unsafe"
)

// ASMIE-NANO constants matching include/asmie/asmie_nano.h.
const (
	NanoMagic   uint32 = C.ASMIE_NANO_MAGIC
	NanoVersion uint16 = C.ASMIE_NANO_VERSION

	NanoFmtTQ2 uint8 = C.ASMIE_NANO_FMT_TQ2
	NanoFmtQ4  uint8 = C.ASMIE_NANO_FMT_Q4

	NanoFlagHasCRC32 uint16 = C.ASMIE_NANO_FLAG_HAS_CRC32
	NanoFlagTieEmb   uint16 = C.ASMIE_NANO_FLAG_TIE_EMB
	NanoFlagXIPFlash uint16 = C.ASMIE_NANO_FLAG_XIP_FLASH

	NanoCtxFlagZeroizeOnReset uint16 = C.ASMIE_NANO_CTX_FLAG_ZEROIZE_ON_RESET
)

// NanoHeader mirrors the frozen 32-byte asmie_nano_hdr_t struct.
type NanoHeader struct {
	Magic         uint32
	Version       uint16
	Flags         uint16
	Dim           uint16
	Hidden        uint16
	Vocab         uint16
	CtxLen        uint16
	NLayers       uint8
	NHeads        uint8
	NKVHeads      uint8
	WeightFmt     uint8
	ActShift      uint8
	RopeBaseShift uint8
	Reserved      uint16
	DataBytes     uint32
	CRC32         uint32
}

func (h NanoHeader) toC() C.asmie_nano_hdr_t {
	return C.asmie_nano_hdr_t{
		magic:           C.uint32_t(h.Magic),
		version:         C.uint16_t(h.Version),
		flags:           C.uint16_t(h.Flags),
		dim:             C.uint16_t(h.Dim),
		hidden:          C.uint16_t(h.Hidden),
		vocab:           C.uint16_t(h.Vocab),
		ctx_len:         C.uint16_t(h.CtxLen),
		n_layers:        C.uint8_t(h.NLayers),
		n_heads:         C.uint8_t(h.NHeads),
		n_kv_heads:      C.uint8_t(h.NKVHeads),
		weight_fmt:      C.uint8_t(h.WeightFmt),
		act_shift:       C.uint8_t(h.ActShift),
		rope_base_shift: C.uint8_t(h.RopeBaseShift),
		reserved:        C.uint16_t(h.Reserved),
		data_bytes:      C.uint32_t(h.DataBytes),
		crc32:           C.uint32_t(h.CRC32),
	}
}

func nanoHeaderFromC(c C.asmie_nano_hdr_t) NanoHeader {
	return NanoHeader{
		Magic:         uint32(c.magic),
		Version:       uint16(c.version),
		Flags:         uint16(c.flags),
		Dim:           uint16(c.dim),
		Hidden:        uint16(c.hidden),
		Vocab:         uint16(c.vocab),
		CtxLen:        uint16(c.ctx_len),
		NLayers:       uint8(c.n_layers),
		NHeads:        uint8(c.n_heads),
		NKVHeads:      uint8(c.n_kv_heads),
		WeightFmt:     uint8(c.weight_fmt),
		ActShift:      uint8(c.act_shift),
		RopeBaseShift: uint8(c.rope_base_shift),
		Reserved:      uint16(c.reserved),
		DataBytes:     uint32(c.data_bytes),
		CRC32:         uint32(c.crc32),
	}
}

func checkNanoRC(rc C.int, op string) error {
	if rc == C.ASMIE_NANO_OK {
		return nil
	}
	return &Error{Op: op, Status: Status(rc)}
}

// NanoBackendName returns the active ASMIE-NANO integer GEMV backend identifier.
func NanoBackendName() string {
	p := C.asmie_nano_backend_name()
	if p == nil {
		return "unknown"
	}
	return C.GoString(p)
}

// NanoSRAMRequired computes exact static SRAM bytes required for hdr, or 0 if invalid.
func NanoSRAMRequired(hdr NanoHeader) uint32 {
	cHdr := hdr.toC()
	return uint32(C.asmie_nano_sram_required(&cHdr))
}

// NanoArgmax computes deterministic greedy argmax over integer logits.
func NanoArgmax(logits []int32) uint16 {
	if len(logits) == 0 {
		return 0
	}
	return uint16(C.asmie_nano_argmax(
		(*C.int32_t)(unsafe.Pointer(&logits[0])),
		C.uint16_t(len(logits)),
	))
}

// NanoSample performs deterministic zero-float integer top-K sampling.
func NanoSample(logits []int32, topK uint16, rngState *uint32) uint16 {
	if len(logits) == 0 || rngState == nil {
		return 0
	}
	cState := C.uint32_t(*rngState)
	tok := C.asmie_nano_sample(
		(*C.int32_t)(unsafe.Pointer(&logits[0])),
		C.uint16_t(len(logits)),
		C.uint16_t(topK),
		&cState,
	)
	*rngState = uint32(cState)
	return uint16(tok)
}

// NanoBuildDemoBlob synthesizes a valid ASMN binary blob.
// Pass cfg == nil for the canonical <2 KB SRAM / <3 KB Flash demo model.
func NanoBuildDemoBlob(cfg *NanoHeader, seed uint32) ([]byte, error) {
	var cCfgPtr *C.asmie_nano_hdr_t
	var cCfg C.asmie_nano_hdr_t
	if cfg != nil {
		cCfg = cfg.toC()
		cCfgPtr = &cCfg
	}
	need := C.asmie_nano_build_demo_blob(nil, 0, cCfgPtr, C.uint32_t(seed))
	if need == 0 {
		return nil, &Error{Op: "asmie_nano_build_demo_blob", Status: StatusInvalidArg}
	}
	out := make([]byte, int(need))
	written := C.asmie_nano_build_demo_blob(
		(*C.uint8_t)(unsafe.Pointer(&out[0])),
		need,
		cCfgPtr,
		C.uint32_t(seed),
	)
	if written == 0 {
		return nil, &Error{Op: "asmie_nano_build_demo_blob", Status: StatusBounds}
	}
	return out[:int(written)], nil
}

// NanoModel is an immutable XIP handle over an ASMN binary blob.
type NanoModel struct {
	mu      sync.Mutex
	raw     *C.asmie_nano_model_t
	blobBuf unsafe.Pointer
}

// LoadNanoModel validates (magic, geometry, bounds, CRC32) and loads an ASMN blob.
func LoadNanoModel(blob []byte) (*NanoModel, error) {
	if len(blob) == 0 {
		return nil, &Error{Op: "LoadNanoModel", Status: StatusInvalidArg}
	}
	cBlob := C.CBytes(blob)
	raw := (*C.asmie_nano_model_t)(C.calloc(1, C.sizeof_asmie_nano_model_t))
	if raw == nil {
		C.free(cBlob)
		return nil, &Error{Op: "calloc(asmie_nano_model_t)", Status: StatusOOM}
	}
	if err := checkNanoRC(
		C.asmie_nano_model_init(raw, (*C.uint8_t)(cBlob), C.uint32_t(len(blob))),
		"asmie_nano_model_init",
	); err != nil {
		C.free(unsafe.Pointer(raw))
		C.free(cBlob)
		return nil, err
	}
	return &NanoModel{raw: raw, blobBuf: cBlob}, nil
}

// Close releases C allocations owned by NanoModel. Close all NanoContext handles first.
func (m *NanoModel) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.raw != nil {
		C.free(unsafe.Pointer(m.raw))
		m.raw = nil
	}
	if m.blobBuf != nil {
		C.free(m.blobBuf)
		m.blobBuf = nil
	}
	return nil
}

// Header returns the decoded 32-byte ASMN header.
func (m *NanoModel) Header() (NanoHeader, error) {
	if m == nil || m.raw == nil {
		return NanoHeader{}, &Error{Op: "NanoModel", Status: StatusState}
	}
	return nanoHeaderFromC(m.raw.hdr), nil
}

// SRAMRequired returns the exact SRAM bytes required to execute this model.
func (m *NanoModel) SRAMRequired() (uint32, error) {
	if m == nil || m.raw == nil {
		return 0, &Error{Op: "NanoModel", Status: StatusState}
	}
	return uint32(C.asmie_nano_sram_required(&m.raw.hdr)), nil
}

// BlobBytes returns the byte size of the loaded ASMN blob.
func (m *NanoModel) BlobBytes() uint32 {
	if m == nil || m.raw == nil {
		return 0
	}
	return uint32(m.raw.blob_bytes)
}

// NanoContext executes zero-float integer Transformer decode steps over a fixed
// static SRAM buffer (<2 KB for the canonical demo). Close() automatically scrubs SRAM.
type NanoContext struct {
	mu      sync.Mutex
	raw     *C.asmie_nano_ctx_t
	sramBuf unsafe.Pointer
	model   *NanoModel
}

// NewNanoContext allocates exact SRAMRequired bytes in C memory and initializes the context.
func NewNanoContext(model *NanoModel) (*NanoContext, error) {
	if model == nil || model.raw == nil {
		return nil, &Error{Op: "NewNanoContext", Status: StatusInvalidArg}
	}
	need := C.asmie_nano_sram_required(&model.raw.hdr)
	if need == 0 {
		return nil, &Error{Op: "asmie_nano_sram_required", Status: StatusInvalidArg}
	}
	sram := C.calloc(1, C.size_t(need))
	if sram == nil {
		return nil, &Error{Op: "calloc(nano_sram)", Status: StatusOOM}
	}
	raw := (*C.asmie_nano_ctx_t)(C.calloc(1, C.sizeof_asmie_nano_ctx_t))
	if raw == nil {
		C.free(sram)
		return nil, &Error{Op: "calloc(asmie_nano_ctx_t)", Status: StatusOOM}
	}
	if err := checkNanoRC(
		C.asmie_nano_ctx_init(raw, model.raw, (*C.uint8_t)(sram), need),
		"asmie_nano_ctx_init",
	); err != nil {
		C.free(unsafe.Pointer(raw))
		C.free(sram)
		return nil, err
	}
	return &NanoContext{raw: raw, sramBuf: sram, model: model}, nil
}

// Close securely zeroizes SRAM and frees C allocations owned by NanoContext.
func (c *NanoContext) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.raw != nil {
		C.asmie_nano_ctx_zeroize(c.raw)
		C.free(unsafe.Pointer(c.raw))
		c.raw = nil
	}
	if c.sramBuf != nil {
		C.free(c.sramBuf)
		c.sramBuf = nil
	}
	c.model = nil
	return nil
}

func (c *NanoContext) ensureValid() error {
	if c == nil || c.raw == nil {
		return &Error{Op: "NanoContext", Status: StatusState}
	}
	return nil
}

// Forward runs one zero-float integer decode step and returns a copied int32 logit slice.
func (c *NanoContext) Forward(tokenID uint16) ([]int32, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return nil, err
	}
	vocab := int(c.model.raw.hdr.vocab)
	logits := make([]int32, vocab)
	if err := checkNanoRC(
		C.asmie_nano_forward(c.raw, C.uint16_t(tokenID), (*C.int32_t)(unsafe.Pointer(&logits[0]))),
		"asmie_nano_forward",
	); err != nil {
		return nil, err
	}
	return logits, nil
}

// ForwardArgmax runs one decode step using internal scratch32 and returns the argmax token ID.
func (c *NanoContext) ForwardArgmax(tokenID uint16) (uint16, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return 0, err
	}
	if err := checkNanoRC(
		C.asmie_nano_forward(c.raw, C.uint16_t(tokenID), nil),
		"asmie_nano_forward",
	); err != nil {
		return 0, err
	}
	return uint16(C.asmie_nano_argmax(c.raw.scratch32, c.model.raw.hdr.vocab)), nil
}

// Reset resets position cursor, counters, and KV cache.
func (c *NanoContext) Reset() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return err
	}
	C.asmie_nano_ctx_reset(c.raw)
	return nil
}

// Zeroize scrubs all activations, KV cache, and scratch SRAM.
func (c *NanoContext) Zeroize() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.ensureValid(); err != nil {
		return err
	}
	C.asmie_nano_ctx_zeroize(c.raw)
	return nil
}

// SRAMBytes returns the size in bytes of the context's static SRAM buffer.
func (c *NanoContext) SRAMBytes() uint32 {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.raw == nil {
		return 0
	}
	return uint32(c.raw.sram_bytes)
}

// TokensDone returns the total number of tokens forwarded since init or reset.
func (c *NanoContext) TokensDone() uint32 {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.raw == nil {
		return 0
	}
	return uint32(c.raw.tokens_done)
}

// GEMVCalls returns the total number of integer GEMV invocations performed.
func (c *NanoContext) GEMVCalls() uint32 {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.raw == nil {
		return 0
	}
	return uint32(c.raw.gemv_calls)
}
