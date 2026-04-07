package main

/*
#include <stdint.h>
#include <stdlib.h>
*/
import "C"

import (
	"encoding/json"
	"fmt"
	"strings"
	"unsafe"

	"wise-lattigo-bindings/internal/he"
)

var registry = he.NewRegistry()

type responseEnvelope struct {
	OK    bool   `json:"ok"`
	Data  any    `json:"data,omitempty"`
	Error string `json:"error,omitempty"`
}

func cStringResponse(data any, err error) *C.char {
	resp := responseEnvelope{OK: err == nil, Data: data}
	if err != nil {
		resp.Error = err.Error()
		resp.Data = nil
	}

	payload, marshalErr := json.Marshal(resp)
	if marshalErr != nil {
		fallback := fmt.Sprintf(`{"ok":false,"error":"failed to marshal response: %s"}`, marshalErr.Error())
		return C.CString(fallback)
	}

	return C.CString(string(payload))
}

func cStringToGoString(v *C.char) string {
	if v == nil {
		return ""
	}
	return C.GoString(v)
}

func safeCStringResponse(op string, fn func() (any, error)) (resp *C.char) {
	defer func() {
		if recovered := recover(); recovered != nil {
			resp = cStringResponse(nil, fmt.Errorf("%s panicked: %v", op, recovered))
		}
	}()

	data, err := fn()
	return cStringResponse(data, err)
}

func decodeJSON[T any](raw string, dst *T) error {
	raw = strings.TrimSpace(raw)
	if raw == "" || raw == "null" {
		return nil
	}
	if err := json.Unmarshal([]byte(raw), dst); err != nil {
		return fmt.Errorf("invalid json payload: %w", err)
	}
	return nil
}

func requireContext(handle uint64) (*he.Context, error) {
	ctx, ok := registry.Get(handle)
	if !ok {
		return nil, fmt.Errorf("unknown context handle: %d", handle)
	}
	return ctx, nil
}

func copyFloat64Slice(ptr *C.double, length C.uint64_t) ([]float64, error) {
	n := int(length)
	if n == 0 {
		return nil, nil
	}
	if ptr == nil {
		return nil, fmt.Errorf("received nil pointer for %d float64 values", n)
	}
	raw := unsafe.Slice((*float64)(unsafe.Pointer(ptr)), n)
	out := make([]float64, n)
	copy(out, raw)
	return out, nil
}

func copyIntSlice(ptr *C.int, length C.uint64_t) ([]int, error) {
	n := int(length)
	if n == 0 {
		return nil, nil
	}
	if ptr == nil {
		return nil, fmt.Errorf("received nil pointer for %d int values", n)
	}
	raw := unsafe.Slice((*C.int)(unsafe.Pointer(ptr)), n)
	out := make([]int, n)
	for i, v := range raw {
		out[i] = int(v)
	}
	return out, nil
}

func copyUint64Slice(ptr *C.uint64_t, length C.uint64_t) ([]uint64, error) {
	n := int(length)
	if n == 0 {
		return nil, nil
	}
	if ptr == nil {
		return nil, fmt.Errorf("received nil pointer for %d uint64 values", n)
	}
	raw := unsafe.Slice((*C.uint64_t)(unsafe.Pointer(ptr)), n)
	out := make([]uint64, n)
	for i, v := range raw {
		out[i] = uint64(v)
	}
	return out, nil
}

//export LattigoInit
func LattigoInit(configJSON *C.char) *C.char {
	return safeCStringResponse("LattigoInit", func() (any, error) {
		var cfg he.InitConfig
		if err := decodeJSON(cStringToGoString(configJSON), &cfg); err != nil {
			return nil, err
		}

		ctx, err := he.NewContext(cfg)
		if err != nil {
			return nil, err
		}

		handle := registry.Store(ctx)
		return ctx.Info(handle), nil
	})
}

//export LattigoGetContextInfo
func LattigoGetContextInfo(handle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoGetContextInfo", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.Info(uint64(handle)), nil
	})
}

//export LattigoResetRuntimeStats
func LattigoResetRuntimeStats(handle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoResetRuntimeStats", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.ResetRuntimeStats(), nil
	})
}

//export LattigoGetRuntimeStats
func LattigoGetRuntimeStats(handle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoGetRuntimeStats", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.GetRuntimeStats(), nil
	})
}

//export LattigoCloseContext
func LattigoCloseContext(handle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoCloseContext", func() (any, error) {
		ctx, ok := registry.Delete(uint64(handle))
		if !ok {
			return nil, fmt.Errorf("unknown context handle: %d", uint64(handle))
		}
		ctx.Close()
		return map[string]any{"handle": uint64(handle), "closed": true}, nil
	})
}

//export LattigoEncryptRealVector
func LattigoEncryptRealVector(handle C.uint64_t, data *C.double, length C.uint64_t, level C.int) *C.char {
	return safeCStringResponse("LattigoEncryptRealVector", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		values, err := copyFloat64Slice(data, length)
		if err != nil {
			return nil, err
		}
		return ctx.Encrypt(values, int(level))
	})
}

//export LattigoDecryptRealVector
func LattigoDecryptRealVector(handle C.uint64_t, ciphertextHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoDecryptRealVector", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.Decrypt(uint64(ciphertextHandle))
	})
}

//export LattigoCiphertextInfo
func LattigoCiphertextInfo(handle C.uint64_t, ciphertextHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoCiphertextInfo", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.CiphertextInfo(uint64(ciphertextHandle))
	})
}

//export LattigoFreeCiphertext
func LattigoFreeCiphertext(handle C.uint64_t, ciphertextHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoFreeCiphertext", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		if err := ctx.FreeCiphertext(uint64(ciphertextHandle)); err != nil {
			return nil, err
		}
		return map[string]any{"handle": uint64(ciphertextHandle), "freed": true}, nil
	})
}

//export LattigoAddCipher
func LattigoAddCipher(handle C.uint64_t, lhs C.uint64_t, rhs C.uint64_t) *C.char {
	return safeCStringResponse("LattigoAddCipher", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.AddCipher(uint64(lhs), uint64(rhs))
	})
}

//export LattigoSubCipher
func LattigoSubCipher(handle C.uint64_t, lhs C.uint64_t, rhs C.uint64_t) *C.char {
	return safeCStringResponse("LattigoSubCipher", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.SubCipher(uint64(lhs), uint64(rhs))
	})
}

//export LattigoAddPlainVector
func LattigoAddPlainVector(handle C.uint64_t, ciphertextHandle C.uint64_t, data *C.double, length C.uint64_t) *C.char {
	return safeCStringResponse("LattigoAddPlainVector", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		values, err := copyFloat64Slice(data, length)
		if err != nil {
			return nil, err
		}
		return ctx.AddPlain(uint64(ciphertextHandle), values)
	})
}

//export LattigoMulPlainVector
func LattigoMulPlainVector(handle C.uint64_t, ciphertextHandle C.uint64_t, data *C.double, length C.uint64_t) *C.char {
	return safeCStringResponse("LattigoMulPlainVector", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		values, err := copyFloat64Slice(data, length)
		if err != nil {
			return nil, err
		}
		return ctx.MulPlain(uint64(ciphertextHandle), values)
	})
}

//export LattigoMulCipher
func LattigoMulCipher(handle C.uint64_t, lhs C.uint64_t, rhs C.uint64_t) *C.char {
	return safeCStringResponse("LattigoMulCipher", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.MulCipher(uint64(lhs), uint64(rhs))
	})
}

//export LattigoRotate
func LattigoRotate(handle C.uint64_t, ciphertextHandle C.uint64_t, offset C.int) *C.char {
	return safeCStringResponse("LattigoRotate", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.Rotate(uint64(ciphertextHandle), int(offset))
	})
}

//export LattigoDropLevel
func LattigoDropLevel(handle C.uint64_t, ciphertextHandle C.uint64_t, levels C.int) *C.char {
	return safeCStringResponse("LattigoDropLevel", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.DropLevel(uint64(ciphertextHandle), int(levels))
	})
}

//export LattigoBootstrap
func LattigoBootstrap(handle C.uint64_t, ciphertextHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoBootstrap", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.Bootstrap(uint64(ciphertextHandle))
	})
}

//export LattigoPrepareBootstrapper
func LattigoPrepareBootstrapper(handle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoPrepareBootstrapper", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.PrepareBootstrapper()
	})
}

//export LattigoSaveContextMaterial
func LattigoSaveContextMaterial(handle C.uint64_t, dirPath *C.char) *C.char {
	return safeCStringResponse("LattigoSaveContextMaterial", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.SaveContextMaterial(cStringToGoString(dirPath))
	})
}

//export LattigoLoadContextMaterial
func LattigoLoadContextMaterial(handle C.uint64_t, dirPath *C.char) *C.char {
	return safeCStringResponse("LattigoLoadContextMaterial", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.LoadContextMaterial(cStringToGoString(dirPath))
	})
}

//export LattigoEncodePlainVector
func LattigoEncodePlainVector(handle C.uint64_t, data *C.double, length C.uint64_t, level C.int) *C.char {
	return safeCStringResponse("LattigoEncodePlainVector", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		values, err := copyFloat64Slice(data, length)
		if err != nil {
			return nil, err
		}
		return ctx.EncodePlain(values, int(level))
	})
}

//export LattigoPlaintextInfo
func LattigoPlaintextInfo(handle C.uint64_t, plaintextHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoPlaintextInfo", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.PlaintextInfo(uint64(plaintextHandle))
	})
}

//export LattigoFreePlaintext
func LattigoFreePlaintext(handle C.uint64_t, plaintextHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoFreePlaintext", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		if err := ctx.FreePlaintext(uint64(plaintextHandle)); err != nil {
			return nil, err
		}
		return map[string]any{"handle": uint64(plaintextHandle), "freed": true}, nil
	})
}

//export LattigoAddPlaintext
func LattigoAddPlaintext(handle C.uint64_t, ciphertextHandle C.uint64_t, plaintextHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoAddPlaintext", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.AddPlaintext(uint64(ciphertextHandle), uint64(plaintextHandle))
	})
}

//export LattigoMulPlaintext
func LattigoMulPlaintext(handle C.uint64_t, ciphertextHandle C.uint64_t, plaintextHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoMulPlaintext", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.MulPlaintext(uint64(ciphertextHandle), uint64(plaintextHandle))
	})
}

//export LattigoSavePlaintext
func LattigoSavePlaintext(handle C.uint64_t, plaintextHandle C.uint64_t, path *C.char) *C.char {
	return safeCStringResponse("LattigoSavePlaintext", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.SavePlaintext(uint64(plaintextHandle), cStringToGoString(path))
	})
}

//export LattigoLoadPlaintext
func LattigoLoadPlaintext(handle C.uint64_t, path *C.char) *C.char {
	return safeCStringResponse("LattigoLoadPlaintext", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.LoadPlaintext(cStringToGoString(path))
	})
}

//export LattigoEvalMonomialPoly
func LattigoEvalMonomialPoly(handle C.uint64_t, ciphertextHandle C.uint64_t, coeffs *C.double, length C.uint64_t) *C.char {
	return safeCStringResponse("LattigoEvalMonomialPoly", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		values, err := copyFloat64Slice(coeffs, length)
		if err != nil {
			return nil, err
		}
		return ctx.EvalMonomialPoly(uint64(ciphertextHandle), values)
	})
}

//export LattigoEvalChebyshev
func LattigoEvalChebyshev(handle C.uint64_t, ciphertextHandle C.uint64_t, coeffs *C.double, length C.uint64_t, intervalA C.double, intervalB C.double) *C.char {
	return safeCStringResponse("LattigoEvalChebyshev", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		values, err := copyFloat64Slice(coeffs, length)
		if err != nil {
			return nil, err
		}
		return ctx.EvalChebyshev(uint64(ciphertextHandle), values, float64(intervalA), float64(intervalB))
	})
}

//export LattigoCreateLinearTransform
func LattigoCreateLinearTransform(handle C.uint64_t, diagIdxs *C.int, diagIdxsLen C.uint64_t, diagData *C.double, diagDataLen C.uint64_t, level C.int, bsgsRatio C.int) *C.char {
	return safeCStringResponse("LattigoCreateLinearTransform", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		idxs, err := copyIntSlice(diagIdxs, diagIdxsLen)
		if err != nil {
			return nil, err
		}
		data, err := copyFloat64Slice(diagData, diagDataLen)
		if err != nil {
			return nil, err
		}
		return ctx.CreateLinearTransform(idxs, data, int(level), int(bsgsRatio))
	})
}

//export LattigoEnsureLinearTransformKeys
func LattigoEnsureLinearTransformKeys(handle C.uint64_t, transformHandles *C.uint64_t, transformHandlesLen C.uint64_t, extraRotations *C.int, extraRotationsLen C.uint64_t) *C.char {
	return safeCStringResponse("LattigoEnsureLinearTransformKeys", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		handles, err := copyUint64Slice(transformHandles, transformHandlesLen)
		if err != nil {
			return nil, err
		}
		rotations, err := copyIntSlice(extraRotations, extraRotationsLen)
		if err != nil {
			return nil, err
		}
		return ctx.EnsureLinearTransformKeys(handles, rotations)
	})
}

//export LattigoEvaluateLinearTransformsMany
func LattigoEvaluateLinearTransformsMany(handle C.uint64_t, ciphertextHandle C.uint64_t, transformHandles *C.uint64_t, transformHandlesLen C.uint64_t) *C.char {
	return safeCStringResponse("LattigoEvaluateLinearTransformsMany", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		handles, err := copyUint64Slice(transformHandles, transformHandlesLen)
		if err != nil {
			return nil, err
		}
		return ctx.EvaluateLinearTransformsMany(uint64(ciphertextHandle), handles)
	})
}

//export LattigoCreateGroupedLinearTransform
func LattigoCreateGroupedLinearTransform(handle C.uint64_t, specJSON *C.char, diagData *C.double, diagDataLen C.uint64_t) *C.char {
	return safeCStringResponse("LattigoCreateGroupedLinearTransform", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		var spec he.GroupedLinearTransformSpec
		if err := decodeJSON(cStringToGoString(specJSON), &spec); err != nil {
			return nil, err
		}
		data, err := copyFloat64Slice(diagData, diagDataLen)
		if err != nil {
			return nil, err
		}
		return ctx.CreateGroupedLinearTransform(spec, data)
	})
}

//export LattigoEnsureGroupedLinearTransformKeys
func LattigoEnsureGroupedLinearTransformKeys(handle C.uint64_t, groupedHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoEnsureGroupedLinearTransformKeys", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.EnsureGroupedLinearTransformKeys(uint64(groupedHandle))
	})
}

//export LattigoEvaluateGroupedLinearTransform
func LattigoEvaluateGroupedLinearTransform(handle C.uint64_t, ciphertextHandles *C.uint64_t, ciphertextHandlesLen C.uint64_t, groupedHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoEvaluateGroupedLinearTransform", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		handles, err := copyUint64Slice(ciphertextHandles, ciphertextHandlesLen)
		if err != nil {
			return nil, err
		}
		return ctx.EvaluateGroupedLinearTransform(handles, uint64(groupedHandle))
	})
}

//export LattigoPrepareGroupedLinearTransformInputs
func LattigoPrepareGroupedLinearTransformInputs(handle C.uint64_t, ciphertextHandles *C.uint64_t, ciphertextHandlesLen C.uint64_t, groupedHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoPrepareGroupedLinearTransformInputs", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		handles, err := copyUint64Slice(ciphertextHandles, ciphertextHandlesLen)
		if err != nil {
			return nil, err
		}
		return ctx.PrepareGroupedLinearTransformInputs(handles, uint64(groupedHandle))
	})
}

//export LattigoEvaluatePreparedGroupedLinearTransform
func LattigoEvaluatePreparedGroupedLinearTransform(handle C.uint64_t, preparedHandle C.uint64_t, groupedHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoEvaluatePreparedGroupedLinearTransform", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.EvaluatePreparedGroupedLinearTransform(uint64(preparedHandle), uint64(groupedHandle))
	})
}

//export LattigoDeleteLinearTransform
func LattigoDeleteLinearTransform(handle C.uint64_t, transformHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoDeleteLinearTransform", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		if err := ctx.DeleteLinearTransform(uint64(transformHandle)); err != nil {
			return nil, err
		}
		return map[string]any{"handle": uint64(transformHandle), "deleted": true}, nil
	})
}

//export LattigoDeleteGroupedLinearTransform
func LattigoDeleteGroupedLinearTransform(handle C.uint64_t, groupedHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoDeleteGroupedLinearTransform", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		if err := ctx.DeleteGroupedLinearTransform(uint64(groupedHandle)); err != nil {
			return nil, err
		}
		return map[string]any{"handle": uint64(groupedHandle), "freed": true}, nil
	})
}

//export LattigoDeletePreparedGroupedLinearTransform
func LattigoDeletePreparedGroupedLinearTransform(handle C.uint64_t, preparedHandle C.uint64_t) *C.char {
	return safeCStringResponse("LattigoDeletePreparedGroupedLinearTransform", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		if err := ctx.DeletePreparedGroupedLinearTransform(uint64(preparedHandle)); err != nil {
			return nil, err
		}
		return map[string]any{"handle": uint64(preparedHandle), "freed": true}, nil
	})
}

//export LattigoSaveLinearTransform
func LattigoSaveLinearTransform(handle C.uint64_t, transformHandle C.uint64_t, path *C.char) *C.char {
	return safeCStringResponse("LattigoSaveLinearTransform", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.SaveLinearTransform(uint64(transformHandle), cStringToGoString(path))
	})
}

//export LattigoSaveGroupedLinearTransform
func LattigoSaveGroupedLinearTransform(handle C.uint64_t, groupedHandle C.uint64_t, path *C.char) *C.char {
	return safeCStringResponse("LattigoSaveGroupedLinearTransform", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.SaveGroupedLinearTransform(uint64(groupedHandle), cStringToGoString(path))
	})
}

//export LattigoLoadLinearTransform
func LattigoLoadLinearTransform(handle C.uint64_t, path *C.char) *C.char {
	return safeCStringResponse("LattigoLoadLinearTransform", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.LoadLinearTransform(cStringToGoString(path))
	})
}

//export LattigoLoadGroupedLinearTransform
func LattigoLoadGroupedLinearTransform(handle C.uint64_t, path *C.char) *C.char {
	return safeCStringResponse("LattigoLoadGroupedLinearTransform", func() (any, error) {
		ctx, err := requireContext(uint64(handle))
		if err != nil {
			return nil, err
		}
		return ctx.LoadGroupedLinearTransform(cStringToGoString(path))
	})
}

//export LattigoFreeCString
func LattigoFreeCString(ptr *C.char) {
	if ptr == nil {
		return
	}
	C.free(unsafe.Pointer(ptr))
}

func main() {}
