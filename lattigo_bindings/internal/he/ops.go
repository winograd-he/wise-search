package he

import (
	"fmt"
	"math"

	commonpolynomial "github.com/tuneinsight/lattigo/v6/circuits/common/polynomial"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

func trimTrailingZeroCoeffs(coeffs []float64) []float64 {
	if len(coeffs) == 0 {
		return nil
	}
	out := make([]float64, len(coeffs))
	copy(out, coeffs)
	for len(out) > 1 && math.Abs(out[len(out)-1]) <= 1e-18 {
		out = out[:len(out)-1]
	}
	return out
}

func closeFloat(a, b float64) bool {
	return math.Abs(a-b) <= 1e-12
}

func constantVector(value float64, slots int) []float64 {
	out := make([]float64, slots)
	for i := range out {
		out[i] = value
	}
	return out
}

func (ctx *Context) Encrypt(values []float64, level int) (CiphertextInfo, error) {
	ct, err := ctx.encryptAtLevel(values, level)
	if err != nil {
		return CiphertextInfo{}, err
	}
	return ctx.storeCiphertext(ct), nil
}

func (ctx *Context) Decrypt(handle uint64) ([]float64, error) {
	ct, err := ctx.getCiphertext(handle)
	if err != nil {
		return nil, err
	}
	values := make([]float64, ct.Slots())
	if err := ctx.encoder.Decode(ctx.decryptor.DecryptNew(ct), values); err != nil {
		return nil, fmt.Errorf("decode ciphertext: %w", err)
	}
	return values, nil
}

func (ctx *Context) FreeCiphertext(handle uint64) error {
	return ctx.deleteCiphertext(handle)
}

func (ctx *Context) AddCipher(lhs, rhs uint64) (CiphertextInfo, error) {
	lct, err := ctx.getCiphertext(lhs)
	if err != nil {
		return CiphertextInfo{}, err
	}
	rct, err := ctx.getCiphertext(rhs)
	if err != nil {
		return CiphertextInfo{}, err
	}
	out, err := ctx.evaluator.AddNew(lct, rct)
	if err != nil {
		return CiphertextInfo{}, fmt.Errorf("add ct+ct: %w", err)
	}
	return ctx.storeCiphertext(out), nil
}

func (ctx *Context) SubCipher(lhs, rhs uint64) (CiphertextInfo, error) {
	lct, err := ctx.getCiphertext(lhs)
	if err != nil {
		return CiphertextInfo{}, err
	}
	rct, err := ctx.getCiphertext(rhs)
	if err != nil {
		return CiphertextInfo{}, err
	}
	out, err := ctx.evaluator.SubNew(lct, rct)
	if err != nil {
		return CiphertextInfo{}, fmt.Errorf("sub ct-ct: %w", err)
	}
	return ctx.storeCiphertext(out), nil
}

func (ctx *Context) AddPlain(handle uint64, values []float64) (CiphertextInfo, error) {
	ct, err := ctx.getCiphertext(handle)
	if err != nil {
		return CiphertextInfo{}, err
	}
	out, err := ctx.evaluator.AddNew(ct, values)
	if err != nil {
		return CiphertextInfo{}, fmt.Errorf("add ct+pt: %w", err)
	}
	return ctx.storeCiphertext(out), nil
}

func (ctx *Context) MulPlain(handle uint64, values []float64) (CiphertextInfo, error) {
	ct, err := ctx.getCiphertext(handle)
	if err != nil {
		return CiphertextInfo{}, err
	}
	out, err := ctx.evaluator.MulRelinNew(ct, values)
	if err != nil {
		return CiphertextInfo{}, fmt.Errorf("mul ct*pt: %w", err)
	}
	if err := ctx.evaluator.Rescale(out, out); err != nil {
		return CiphertextInfo{}, fmt.Errorf("rescale ct*pt: %w", err)
	}
	return ctx.storeCiphertext(out), nil
}

func (ctx *Context) MulCipher(lhs, rhs uint64) (CiphertextInfo, error) {
	lct, err := ctx.getCiphertext(lhs)
	if err != nil {
		return CiphertextInfo{}, err
	}
	rct, err := ctx.getCiphertext(rhs)
	if err != nil {
		return CiphertextInfo{}, err
	}
	out, err := ctx.evaluator.MulRelinNew(lct, rct)
	if err != nil {
		return CiphertextInfo{}, fmt.Errorf("mul ct*ct: %w", err)
	}
	if err := ctx.evaluator.Rescale(out, out); err != nil {
		return CiphertextInfo{}, fmt.Errorf("rescale ct*ct: %w", err)
	}
	return ctx.storeCiphertext(out), nil
}

func (ctx *Context) Rotate(handle uint64, offset int) (CiphertextInfo, error) {
	ct, err := ctx.getCiphertext(handle)
	if err != nil {
		return CiphertextInfo{}, err
	}
	if err := ctx.ensureRotationKeys([]int{offset}); err != nil {
		return CiphertextInfo{}, err
	}
	out, err := ctx.evaluator.RotateNew(ct, offset)
	if err != nil {
		return CiphertextInfo{}, fmt.Errorf("rotate ciphertext: %w", err)
	}
	return ctx.storeCiphertext(out), nil
}

func (ctx *Context) DropLevel(handle uint64, levels int) (CiphertextInfo, error) {
	ct, err := ctx.getCiphertext(handle)
	if err != nil {
		return CiphertextInfo{}, err
	}
	if levels < 0 {
		return CiphertextInfo{}, fmt.Errorf("levels must be >= 0, got %d", levels)
	}
	if ct.Level() < levels {
		return CiphertextInfo{}, fmt.Errorf("cannot drop %d levels from ciphertext at level %d", levels, ct.Level())
	}
	out := ctx.evaluator.DropLevelNew(ct, levels)
	return ctx.storeCiphertext(out), nil
}

func (ctx *Context) Bootstrap(handle uint64) (CiphertextInfo, error) {
	ct, err := ctx.getCiphertext(handle)
	if err != nil {
		return CiphertextInfo{}, err
	}
	ctx.observeRuntimeStats()
	if err := ctx.ensureBootstrapper(); err != nil {
		return CiphertextInfo{}, err
	}
	out, err := ctx.bootstrapper.Bootstrap(ct)
	if err != nil {
		return CiphertextInfo{}, fmt.Errorf("bootstrap ciphertext: %w", err)
	}
	ctx.observeRuntimeStats()
	return ctx.storeCiphertext(out), nil
}

func (ctx *Context) PrepareBootstrapper() (map[string]any, error) {
	if err := ctx.ensureBootstrapper(); err != nil {
		return nil, err
	}
	return map[string]any{
		"bootstrap_enabled": true,
		"bootstrap_depth":   ctx.bootstrapParams.Depth(),
	}, nil
}

func (ctx *Context) EvalMonomialPoly(handle uint64, coeffs []float64) (CiphertextInfoWithStats, error) {
	ct, err := ctx.getCiphertext(handle)
	if err != nil {
		return CiphertextInfoWithStats{}, err
	}
	coeffs = trimTrailingZeroCoeffs(coeffs)
	if len(coeffs) == 0 {
		return CiphertextInfoWithStats{}, fmt.Errorf("polynomial coefficients cannot be empty")
	}
	if len(coeffs) == 1 {
		out, err := ctx.encryptAtLevel(constantVector(coeffs[0], ctx.params.MaxSlots()), ct.Level())
		if err != nil {
			return CiphertextInfoWithStats{}, err
		}
		return CiphertextInfoWithStats{CiphertextInfo: ctx.storeCiphertext(out)}, nil
	}
	ctx.observeRuntimeStats()

	poly := commonpolynomial.NewPolynomial(bignum.NewPolynomial(bignum.Monomial, coeffs, nil))
	polyEval, counter := newPolynomialEvaluatorWithStats(ctx.params, ctx.evaluator)
	levelsConsumedPerRescaling := ctx.params.LevelsConsumedPerRescaling()
	out, err := polyEval.Evaluate(
		ct,
		poly,
		ctx.params.DefaultScale(),
		levelsConsumedPerRescaling,
		simEvaluator{params: ctx.params, levelsConsumedPerRescaling: levelsConsumedPerRescaling},
	)
	if err != nil {
		return CiphertextInfoWithStats{}, fmt.Errorf("evaluate monomial polynomial: %w", err)
	}
	ctx.observeRuntimeStats()
	return CiphertextInfoWithStats{
		CiphertextInfo: ctx.storeCiphertext(out),
		Stats:          counter.Stats(),
	}, nil
}

func (ctx *Context) EvalChebyshev(handle uint64, coeffs []float64, intervalA, intervalB float64) (CiphertextInfoWithStats, error) {
	ct, err := ctx.getCiphertext(handle)
	if err != nil {
		return CiphertextInfoWithStats{}, err
	}
	if !(intervalA < intervalB) {
		return CiphertextInfoWithStats{}, fmt.Errorf("invalid Chebyshev interval [%f, %f]", intervalA, intervalB)
	}
	coeffs = trimTrailingZeroCoeffs(coeffs)
	if len(coeffs) == 0 {
		return CiphertextInfoWithStats{}, fmt.Errorf("Chebyshev coefficients cannot be empty")
	}
	if len(coeffs) == 1 {
		out, err := ctx.encryptAtLevel(constantVector(coeffs[0], ctx.params.MaxSlots()), ct.Level())
		if err != nil {
			return CiphertextInfoWithStats{}, err
		}
		return CiphertextInfoWithStats{CiphertextInfo: ctx.storeCiphertext(out)}, nil
	}
	ctx.observeRuntimeStats()

	poly := commonpolynomial.NewPolynomial(bignum.NewPolynomial(bignum.Chebyshev, coeffs, [2]float64{intervalA, intervalB}))
	countingEval := newCountingEvaluator(ctx.evaluator)
	input := ct
	if !(closeFloat(intervalA, -1.0) && closeFloat(intervalB, 1.0)) {
		scalar, constant := poly.ChangeOfBasis()
		shifted, err := countingEval.MulNew(ct, scalar)
		if err != nil {
			return CiphertextInfoWithStats{}, fmt.Errorf("Chebyshev change-of-basis multiply: %w", err)
		}
		if err := countingEval.Add(shifted, constant, shifted); err != nil {
			return CiphertextInfoWithStats{}, fmt.Errorf("Chebyshev change-of-basis add: %w", err)
		}
		if err := countingEval.Rescale(shifted, shifted); err != nil {
			return CiphertextInfoWithStats{}, fmt.Errorf("Chebyshev change-of-basis rescale: %w", err)
		}
		input = shifted
		ctx.observeRuntimeStats()
	}

	polyEval := commonpolynomial.Evaluator[*bignum.Complex]{
		Evaluator:         countingEval,
		CoefficientGetter: coefficientGetter{values: make([]*bignum.Complex, ctx.params.MaxSlots())},
	}
	levelsConsumedPerRescaling := ctx.params.LevelsConsumedPerRescaling()
	out, err := polyEval.Evaluate(
		input,
		poly,
		ctx.params.DefaultScale(),
		levelsConsumedPerRescaling,
		simEvaluator{params: ctx.params, levelsConsumedPerRescaling: levelsConsumedPerRescaling},
	)
	if err != nil {
		return CiphertextInfoWithStats{}, fmt.Errorf("evaluate Chebyshev polynomial: %w", err)
	}
	ctx.observeRuntimeStats()
	return CiphertextInfoWithStats{
		CiphertextInfo: ctx.storeCiphertext(out),
		Stats:          countingEval.Stats(),
	}, nil
}
