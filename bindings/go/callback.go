package asmie

/*
#include <stddef.h>
#include <stdint.h>
*/
import "C"

import (
	"runtime/cgo"
	"unsafe"
)

//export asmieGoTokenCallback
func asmieGoTokenCallback(handleVal C.uintptr_t, tokenID C.int32_t, piece *C.char, pieceLen C.size_t) C.int {
	if handleVal == 0 {
		return 0
	}
	h := cgo.Handle(handleVal)
	cb, ok := h.Value().(TokenCallback)
	if !ok || cb == nil {
		return 0
	}
	var s string
	if piece != nil && pieceLen > 0 {
		s = C.GoStringN(piece, C.int(pieceLen))
	}
	if !cb(int32(tokenID), s) {
		return 1
	}
	return 0
}

// Keep unsafe import referenced cleanly across Go versions if needed.
var _ = unsafe.Sizeof(uintptr(0))
