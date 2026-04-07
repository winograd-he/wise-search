package he

import (
	"fmt"
	"math/big"
	"math/bits"

	commonpolynomial "github.com/tuneinsight/lattigo/v6/circuits/common/polynomial"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

type OpStats struct {
	PtxtCtxtAdd int `json:"ptxt_ctxt_add"`
	PtxtCtxtMul int `json:"ptxt_ctxt_mul"`
	CtxtCtxtAdd int `json:"ctxt_ctxt_add"`
	CtxtCtxtMul int `json:"ctxt_ctxt_mul"`
	Rotations   int `json:"rotations"`
}

func (s *OpStats) Merge(other OpStats) {
	s.PtxtCtxtAdd += other.PtxtCtxtAdd
	s.PtxtCtxtMul += other.PtxtCtxtMul
	s.CtxtCtxtAdd += other.CtxtCtxtAdd
	s.CtxtCtxtMul += other.CtxtCtxtMul
	s.Rotations += other.Rotations
}

type CiphertextInfoWithStats struct {
	CiphertextInfo
	Stats OpStats `json:"stats"`
}

type CiphertextBatchInfoWithStats struct {
	Outputs []CiphertextInfo `json:"outputs"`
	Stats   OpStats          `json:"stats"`
}

type countingEvaluator struct {
	*ckks.Evaluator
	stats OpStats
}

func newCountingEvaluator(base *ckks.Evaluator) *countingEvaluator {
	return &countingEvaluator{Evaluator: base}
}

func operandIsCiphertext(op rlwe.Operand) bool {
	switch op.(type) {
	case *rlwe.Ciphertext, rlwe.Ciphertext:
		return true
	default:
		return false
	}
}

func (eval *countingEvaluator) Stats() OpStats {
	return eval.stats
}

func (eval *countingEvaluator) Add(op0 *rlwe.Ciphertext, op1 rlwe.Operand, opOut *rlwe.Ciphertext) error {
	if operandIsCiphertext(op1) {
		eval.stats.CtxtCtxtAdd++
	} else {
		eval.stats.PtxtCtxtAdd++
	}
	return eval.Evaluator.Add(op0, op1, opOut)
}

func (eval *countingEvaluator) AddNew(op0 *rlwe.Ciphertext, op1 rlwe.Operand) (*rlwe.Ciphertext, error) {
	if operandIsCiphertext(op1) {
		eval.stats.CtxtCtxtAdd++
	} else {
		eval.stats.PtxtCtxtAdd++
	}
	return eval.Evaluator.AddNew(op0, op1)
}

func (eval *countingEvaluator) Sub(op0 *rlwe.Ciphertext, op1 rlwe.Operand, opOut *rlwe.Ciphertext) error {
	if operandIsCiphertext(op1) {
		eval.stats.CtxtCtxtAdd++
	} else {
		eval.stats.PtxtCtxtAdd++
	}
	return eval.Evaluator.Sub(op0, op1, opOut)
}

func (eval *countingEvaluator) SubNew(op0 *rlwe.Ciphertext, op1 rlwe.Operand) (*rlwe.Ciphertext, error) {
	if operandIsCiphertext(op1) {
		eval.stats.CtxtCtxtAdd++
	} else {
		eval.stats.PtxtCtxtAdd++
	}
	return eval.Evaluator.SubNew(op0, op1)
}

func (eval *countingEvaluator) Mul(op0 *rlwe.Ciphertext, op1 rlwe.Operand, opOut *rlwe.Ciphertext) error {
	if operandIsCiphertext(op1) {
		eval.stats.CtxtCtxtMul++
	} else {
		eval.stats.PtxtCtxtMul++
	}
	return eval.Evaluator.Mul(op0, op1, opOut)
}

func (eval *countingEvaluator) MulNew(op0 *rlwe.Ciphertext, op1 rlwe.Operand) (*rlwe.Ciphertext, error) {
	if operandIsCiphertext(op1) {
		eval.stats.CtxtCtxtMul++
	} else {
		eval.stats.PtxtCtxtMul++
	}
	return eval.Evaluator.MulNew(op0, op1)
}

func (eval *countingEvaluator) MulRelin(op0 *rlwe.Ciphertext, op1 rlwe.Operand, opOut *rlwe.Ciphertext) error {
	if operandIsCiphertext(op1) {
		eval.stats.CtxtCtxtMul++
	} else {
		eval.stats.PtxtCtxtMul++
	}
	return eval.Evaluator.MulRelin(op0, op1, opOut)
}

func (eval *countingEvaluator) MulRelinNew(op0 *rlwe.Ciphertext, op1 rlwe.Operand) (*rlwe.Ciphertext, error) {
	if operandIsCiphertext(op1) {
		eval.stats.CtxtCtxtMul++
	} else {
		eval.stats.PtxtCtxtMul++
	}
	return eval.Evaluator.MulRelinNew(op0, op1)
}

func (eval *countingEvaluator) MulThenAdd(op0 *rlwe.Ciphertext, op1 rlwe.Operand, opOut *rlwe.Ciphertext) error {
	if operandIsCiphertext(op1) {
		eval.stats.CtxtCtxtMul++
	} else {
		eval.stats.PtxtCtxtMul++
	}
	eval.stats.CtxtCtxtAdd++
	return eval.Evaluator.MulThenAdd(op0, op1, opOut)
}

func (eval *countingEvaluator) Relinearize(op0, op1 *rlwe.Ciphertext) error {
	return eval.Evaluator.Relinearize(op0, op1)
}

func (eval *countingEvaluator) Rescale(op0, op1 *rlwe.Ciphertext) error {
	return eval.Evaluator.Rescale(op0, op1)
}

type coefficientGetter struct {
	values []*bignum.Complex
}

func (c coefficientGetter) GetVectorCoefficient(pol commonpolynomial.PolynomialVector, k int) (values []*bignum.Complex) {
	values = c.values
	for j := range values {
		values[j] = nil
	}
	for i, p := range pol.Value {
		for _, j := range pol.Mapping[i] {
			values[j] = p.Coeffs[k]
		}
	}
	return
}

func (c coefficientGetter) GetSingleCoefficient(pol commonpolynomial.Polynomial, k int) (value *bignum.Complex) {
	return pol.Coeffs[k]
}

type simEvaluator struct {
	params                     ckks.Parameters
	levelsConsumedPerRescaling int
}

func (d simEvaluator) PolynomialDepth(degree int) int {
	if degree <= 0 {
		panic(fmt.Errorf("invalid degree: degree=%d should be greater than zero", degree))
	}
	return d.levelsConsumedPerRescaling * (bits.Len64(uint64(degree)) - 1)
}

func (d simEvaluator) Rescale(op0 *commonpolynomial.SimOperand) {
	for i := 0; i < d.levelsConsumedPerRescaling; i++ {
		op0.Scale = op0.Scale.Div(rlwe.NewScale(d.params.Q()[op0.Level]))
		op0.Level--
	}
}

func (d simEvaluator) MulNew(op0, op1 *commonpolynomial.SimOperand) (opOut *commonpolynomial.SimOperand) {
	opOut = new(commonpolynomial.SimOperand)
	opOut.Level = utils.Min(op0.Level, op1.Level)
	opOut.Scale = op0.Scale.Mul(op1.Scale)
	return
}

func (d simEvaluator) UpdateLevelAndScaleBabyStep(lead bool, tLevelOld int, tScaleOld rlwe.Scale) (tLevelNew int, tScaleNew rlwe.Scale) {
	tLevelNew = tLevelOld
	tScaleNew = tScaleOld
	if lead {
		for i := 0; i < d.levelsConsumedPerRescaling; i++ {
			tScaleNew = tScaleNew.Mul(rlwe.NewScale(d.params.Q()[tLevelNew-i]))
		}
	}
	return
}

func (d simEvaluator) UpdateLevelAndScaleGiantStep(lead bool, tLevelOld int, tScaleOld, xPowScale rlwe.Scale) (tLevelNew int, tScaleNew rlwe.Scale) {
	Q := d.params.Q()

	var qi *big.Int
	if lead {
		qi = bignum.NewInt(Q[tLevelOld])
		for i := 1; i < d.levelsConsumedPerRescaling; i++ {
			qi.Mul(qi, bignum.NewInt(Q[tLevelOld-i]))
		}
	} else {
		qi = bignum.NewInt(Q[tLevelOld+d.levelsConsumedPerRescaling])
		for i := 1; i < d.levelsConsumedPerRescaling; i++ {
			qi.Mul(qi, bignum.NewInt(Q[tLevelOld+d.levelsConsumedPerRescaling-i]))
		}
	}

	tLevelNew = tLevelOld + d.levelsConsumedPerRescaling
	tScaleNew = tScaleOld.Mul(rlwe.NewScale(qi))
	tScaleNew = tScaleNew.Div(xPowScale)
	return
}

func newPolynomialEvaluatorWithStats(params ckks.Parameters, base *ckks.Evaluator) (commonpolynomial.Evaluator[*bignum.Complex], *countingEvaluator) {
	counter := newCountingEvaluator(base)
	return commonpolynomial.Evaluator[*bignum.Complex]{
		Evaluator:         counter,
		CoefficientGetter: coefficientGetter{values: make([]*bignum.Complex, params.MaxSlots())},
	}, counter
}
