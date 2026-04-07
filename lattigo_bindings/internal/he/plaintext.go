package he

import (
	"fmt"
	"os"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

func (ctx *Context) plainInfo(handle uint64, pt *rlwe.Plaintext) PlaintextInfo {
	return PlaintextInfo{
		Handle: handle,
		Level:  pt.Level(),
		Slots:  pt.Slots(),
		Scale:  pt.Scale.Float64(),
	}
}

func (ctx *Context) EncodePlain(values []float64, level int) (PlaintextInfo, error) {
	pt, err := ctx.encodePlainAtLevel(values, level)
	if err != nil {
		return PlaintextInfo{}, err
	}
	handle := ctx.storePlaintext(pt)
	return ctx.plainInfo(handle, pt), nil
}

func (ctx *Context) PlaintextInfo(handle uint64) (PlaintextInfo, error) {
	pt, err := ctx.getPlaintext(handle)
	if err != nil {
		return PlaintextInfo{}, err
	}
	return ctx.plainInfo(handle, pt), nil
}

func (ctx *Context) FreePlaintext(handle uint64) error {
	return ctx.deletePlaintext(handle)
}

func (ctx *Context) AddPlaintext(ciphertextHandle, plaintextHandle uint64) (CiphertextInfo, error) {
	ct, err := ctx.getCiphertext(ciphertextHandle)
	if err != nil {
		return CiphertextInfo{}, err
	}
	pt, err := ctx.getPlaintext(plaintextHandle)
	if err != nil {
		return CiphertextInfo{}, err
	}
	out, err := ctx.evaluator.AddNew(ct, pt)
	if err != nil {
		return CiphertextInfo{}, fmt.Errorf("add ct+encoded-pt: %w", err)
	}
	return ctx.storeCiphertext(out), nil
}

func (ctx *Context) MulPlaintext(ciphertextHandle, plaintextHandle uint64) (CiphertextInfo, error) {
	ct, err := ctx.getCiphertext(ciphertextHandle)
	if err != nil {
		return CiphertextInfo{}, err
	}
	pt, err := ctx.getPlaintext(plaintextHandle)
	if err != nil {
		return CiphertextInfo{}, err
	}
	out, err := ctx.evaluator.MulRelinNew(ct, pt)
	if err != nil {
		return CiphertextInfo{}, fmt.Errorf("mul ct*encoded-pt: %w", err)
	}
	if err := ctx.evaluator.Rescale(out, out); err != nil {
		return CiphertextInfo{}, fmt.Errorf("rescale ct*encoded-pt: %w", err)
	}
	return ctx.storeCiphertext(out), nil
}

func (ctx *Context) SavePlaintext(handle uint64, path string) (map[string]any, error) {
	pt, err := ctx.getPlaintext(handle)
	if err != nil {
		return nil, err
	}
	data, err := pt.MarshalBinary()
	if err != nil {
		return nil, fmt.Errorf("marshal plaintext: %w", err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return nil, fmt.Errorf("write plaintext %q: %w", path, err)
	}
	info, err := ctx.PlaintextInfo(handle)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"path":   path,
		"handle": info.Handle,
		"level":  info.Level,
		"slots":  info.Slots,
		"scale":  info.Scale,
	}, nil
}

func (ctx *Context) LoadPlaintext(path string) (PlaintextInfo, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return PlaintextInfo{}, fmt.Errorf("read plaintext %q: %w", path, err)
	}
	pt := &rlwe.Plaintext{}
	if err := pt.UnmarshalBinary(data); err != nil {
		return PlaintextInfo{}, fmt.Errorf("unmarshal plaintext %q: %w", path, err)
	}
	handle := ctx.storePlaintext(pt)
	return ctx.plainInfo(handle, pt), nil
}
