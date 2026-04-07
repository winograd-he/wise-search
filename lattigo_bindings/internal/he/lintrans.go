package he

import (
	"encoding/gob"
	"fmt"
	"io"
	"math"
	"os"
	"sort"

	ckkslintrans "github.com/tuneinsight/lattigo/v6/circuits/ckks/lintrans"
	commonlintrans "github.com/tuneinsight/lattigo/v6/circuits/common/lintrans"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
)

type LinearTransformInfo struct {
	Handle uint64 `json:"handle"`
}

type linearTransformDisk struct {
	LevelQ                    int
	LevelP                    int
	LogRows                   int
	LogCols                   int
	LogBabyStepGiantStepRatio int
	DiagIndices               []int
	DiagPolys                 [][]byte
}

type GroupedLinearTransformInfo struct {
	Handle uint64 `json:"handle"`
}

type PreparedGroupedLinearTransformInfo struct {
	Handle uint64 `json:"handle"`
}

type GroupedLinearTransformSpec struct {
	LevelQ          int                    `json:"level_q"`
	OutputRotations int                    `json:"output_rotations"`
	N1              int                    `json:"n1"`
	TRows           int                    `json:"t_rows"`
	TCols           int                    `json:"t_cols"`
	VBS             [][]int                `json:"v_bs"`
	Rows            []GroupedLinearRowSpec `json:"rows"`
}

type GroupedLinearRowSpec struct {
	Groups []GroupedLinearGroupSpec `json:"groups"`
}

type GroupedLinearGroupSpec struct {
	GS    int                     `json:"gs"`
	Terms []GroupedLinearTermSpec `json:"terms"`
}

type GroupedLinearTermSpec struct {
	By         int `json:"by"`
	BS         int `json:"bs"`
	DataOffset int `json:"data_offset"`
}

type GroupedLinearTransform struct {
	LevelQ          int
	LevelP          int
	LogRows         int
	LogCols         int
	OutputRotations int
	N1              int
	TRows           int
	TCols           int
	VBS             [][]int
	Rows            []GroupedLinearRow
}

type preparedGroupedLinearInput struct {
	ct        *rlwe.Ciphertext
	ct0TimesP ring.Poly
	ct1TimesP ring.Poly
	preRot    map[int]*rlwe.Element[ringqp.Poly]
}

type PreparedGroupedLinearTransform struct {
	LevelQ   int
	LevelP   int
	Inputs   []*rlwe.Ciphertext
	Prepared []preparedGroupedLinearInput
}

type GroupedLinearRow struct {
	Groups []GroupedLinearGroup
}

type GroupedLinearGroup struct {
	GS    int
	Terms []GroupedLinearTerm
}

type GroupedLinearTerm struct {
	By   int
	BS   int
	Poly ringqp.Poly
}

type groupedLinearTransformDisk struct {
	LevelQ          int
	LevelP          int
	LogRows         int
	LogCols         int
	OutputRotations int
	N1              int
	TRows           int
	TCols           int
	VBS             [][]int
	Rows            []groupedLinearRowDisk
}

const groupedLinearTransformStreamMagic = "WGLT2\n"

type groupedLinearTransformDiskHeader struct {
	LevelQ          int
	LevelP          int
	LogRows         int
	LogCols         int
	OutputRotations int
	N1              int
	TRows           int
	TCols           int
	VBS             [][]int
	RowCount        int
}

type groupedLinearRowDiskHeader struct {
	GroupCount int
}

type groupedLinearGroupDiskHeader struct {
	GS        int
	TermCount int
}

type groupedLinearRowDisk struct {
	Groups []groupedLinearGroupDisk
}

type groupedLinearGroupDisk struct {
	GS    int
	Terms []groupedLinearTermDisk
}

type groupedLinearTermDisk struct {
	By   int
	BS   int
	Poly []byte
}

func bsgsLogRatio(ratio int) int {
	if ratio <= 1 {
		return 0
	}
	return int(math.Round(math.Log2(float64(ratio))))
}

func linearTransformBatchStats(transforms []ckkslintrans.LinearTransformation) OpStats {
	stats := OpStats{}
	preRotCache := map[int]struct{}{}

	for _, transform := range transforms {
		diagCount := len(transform.Vec)
		stats.PtxtCtxtMul += diagCount
		if diagCount > 1 {
			stats.CtxtCtxtAdd += diagCount - 1
		}

		if transform.N1 == 0 {
			for diag := range transform.Vec {
				if diag != 0 {
					stats.Rotations++
				}
			}
			continue
		}

		index, _, rotN2 := commonlintrans.LinearTransformation(transform).BSGSIndex()
		nextCache := map[int]struct{}{}
		for _, rot := range rotN2 {
			if rot == 0 {
				continue
			}
			nextCache[rot] = struct{}{}
			if _, ok := preRotCache[rot]; !ok {
				stats.Rotations++
			}
		}
		preRotCache = nextCache
		for outer := range index {
			if outer != 0 {
				stats.Rotations++
			}
		}
	}

	return stats
}

func groupedLinearTransformStats(plan *GroupedLinearTransform) OpStats {
	stats := OpStats{}
	if plan == nil {
		return stats
	}

	for _, values := range plan.VBS {
		for _, bs := range values {
			if bs != 0 {
				stats.Rotations++
			}
		}
	}

	for _, row := range plan.Rows {
		groupCount := 0
		for _, group := range row.Groups {
			termCount := len(group.Terms)
			stats.PtxtCtxtMul += termCount
			if termCount > 1 {
				stats.CtxtCtxtAdd += termCount - 1
			}
			if termCount > 0 {
				groupCount++
				if group.GS != 0 {
					stats.Rotations++
				}
			}
		}
		if groupCount > 1 {
			stats.CtxtCtxtAdd += groupCount - 1
		}
	}

	if plan.OutputRotations > 0 && len(plan.Rows) > 0 {
		stats.Rotations += len(plan.Rows) * plan.OutputRotations
		stats.CtxtCtxtAdd += len(plan.Rows) * plan.OutputRotations
	}

	return stats
}

func (ctx *Context) storeLinearTransform(transform ckkslintrans.LinearTransformation) LinearTransformInfo {
	ctx.ltMu.Lock()
	defer ctx.ltMu.Unlock()

	handle := ctx.nextLTID
	ctx.nextLTID++
	ctx.linearTransforms[handle] = transform
	return LinearTransformInfo{Handle: handle}
}

func (ctx *Context) storeGroupedLinearTransform(plan *GroupedLinearTransform) GroupedLinearTransformInfo {
	ctx.gltMu.Lock()
	defer ctx.gltMu.Unlock()

	handle := ctx.nextGLTID
	ctx.nextGLTID++
	ctx.groupedLintrans[handle] = plan
	return GroupedLinearTransformInfo{Handle: handle}
}

func (ctx *Context) storePreparedGroupedLinearTransform(prepared *PreparedGroupedLinearTransform) PreparedGroupedLinearTransformInfo {
	ctx.pgltMu.Lock()
	defer ctx.pgltMu.Unlock()

	handle := ctx.nextPGLTID
	ctx.nextPGLTID++
	ctx.preparedGrouped[handle] = prepared
	return PreparedGroupedLinearTransformInfo{Handle: handle}
}

func (ctx *Context) getLinearTransform(handle uint64) (ckkslintrans.LinearTransformation, error) {
	ctx.ltMu.RLock()
	defer ctx.ltMu.RUnlock()

	transform, ok := ctx.linearTransforms[handle]
	if !ok {
		return ckkslintrans.LinearTransformation{}, fmt.Errorf("unknown linear transform handle: %d", handle)
	}
	return transform, nil
}

func (ctx *Context) getGroupedLinearTransform(handle uint64) (*GroupedLinearTransform, error) {
	ctx.gltMu.RLock()
	defer ctx.gltMu.RUnlock()

	plan, ok := ctx.groupedLintrans[handle]
	if !ok {
		return nil, fmt.Errorf("unknown grouped linear transform handle: %d", handle)
	}
	return plan, nil
}

func (ctx *Context) getPreparedGroupedLinearTransform(handle uint64) (*PreparedGroupedLinearTransform, error) {
	ctx.pgltMu.RLock()
	defer ctx.pgltMu.RUnlock()

	prepared, ok := ctx.preparedGrouped[handle]
	if !ok {
		return nil, fmt.Errorf("unknown prepared grouped linear transform handle: %d", handle)
	}
	return prepared, nil
}

func (ctx *Context) DeleteLinearTransform(handle uint64) error {
	ctx.ltMu.Lock()
	defer ctx.ltMu.Unlock()

	if _, ok := ctx.linearTransforms[handle]; !ok {
		return fmt.Errorf("unknown linear transform handle: %d", handle)
	}
	delete(ctx.linearTransforms, handle)
	return nil
}

func (ctx *Context) DeleteGroupedLinearTransform(handle uint64) error {
	ctx.gltMu.Lock()
	defer ctx.gltMu.Unlock()

	if _, ok := ctx.groupedLintrans[handle]; !ok {
		return fmt.Errorf("unknown grouped linear transform handle: %d", handle)
	}
	delete(ctx.groupedLintrans, handle)
	return nil
}

func (ctx *Context) DeletePreparedGroupedLinearTransform(handle uint64) error {
	ctx.pgltMu.Lock()
	defer ctx.pgltMu.Unlock()

	if _, ok := ctx.preparedGrouped[handle]; !ok {
		return fmt.Errorf("unknown prepared grouped linear transform handle: %d", handle)
	}
	delete(ctx.preparedGrouped, handle)
	return nil
}

func (ctx *Context) encodeGroupedLinearDiag(values []float64, levelQ int) (ringqp.Poly, error) {
	if levelQ < 0 || levelQ > ctx.params.MaxLevel() {
		return ringqp.Poly{}, fmt.Errorf("invalid grouped linear transform level %d", levelQ)
	}

	slots := ctx.params.MaxSlots()
	if len(values) != slots {
		return ringqp.Poly{}, fmt.Errorf("expected %d grouped diagonal coefficients, got %d", slots, len(values))
	}

	meta := &rlwe.MetaData{
		PlaintextMetaData: rlwe.PlaintextMetaData{
			LogDimensions: ring.Dimensions{Rows: 0, Cols: ctx.params.LogMaxSlots()},
			Scale:         rlwe.NewScale(ctx.params.Q()[levelQ]),
			IsBatched:     true,
		},
		CiphertextMetaData: rlwe.CiphertextMetaData{
			IsNTT:        true,
			IsMontgomery: true,
		},
	}

	poly := ctx.params.RingQP().AtLevel(levelQ, ctx.params.MaxLevelP()).NewPoly()
	if err := ctx.encoder.Embed(values, meta, poly); err != nil {
		return ringqp.Poly{}, fmt.Errorf("encode grouped linear diagonal: %w", err)
	}
	return poly, nil
}

func (ctx *Context) CreateGroupedLinearTransform(spec GroupedLinearTransformSpec, diagData []float64) (GroupedLinearTransformInfo, error) {
	if spec.TRows <= 0 {
		return GroupedLinearTransformInfo{}, fmt.Errorf("grouped linear transform must have positive t_rows")
	}
	if spec.TCols <= 0 {
		return GroupedLinearTransformInfo{}, fmt.Errorf("grouped linear transform must have positive t_cols")
	}
	if len(spec.VBS) != spec.TCols {
		return GroupedLinearTransformInfo{}, fmt.Errorf("expected %d v_bs entries, got %d", spec.TCols, len(spec.VBS))
	}
	if len(spec.Rows) != spec.TRows {
		return GroupedLinearTransformInfo{}, fmt.Errorf("expected %d rows, got %d", spec.TRows, len(spec.Rows))
	}

	slots := ctx.params.MaxSlots()
	levelP := ctx.params.MaxLevelP()
	rows := make([]GroupedLinearRow, len(spec.Rows))
	for rowIdx, rowSpec := range spec.Rows {
		groups := make([]GroupedLinearGroup, len(rowSpec.Groups))
		for groupIdx, groupSpec := range rowSpec.Groups {
			terms := make([]GroupedLinearTerm, len(groupSpec.Terms))
			for termIdx, termSpec := range groupSpec.Terms {
				if termSpec.By < 0 || termSpec.By >= spec.TCols {
					return GroupedLinearTransformInfo{}, fmt.Errorf("row %d group %d term %d has invalid by=%d", rowIdx, groupIdx, termIdx, termSpec.By)
				}
				if termSpec.DataOffset < 0 || termSpec.DataOffset+slots > len(diagData) {
					return GroupedLinearTransformInfo{}, fmt.Errorf(
						"row %d group %d term %d has invalid data_offset=%d for %d coefficients",
						rowIdx,
						groupIdx,
						termIdx,
						termSpec.DataOffset,
						len(diagData),
					)
				}
				poly, err := ctx.encodeGroupedLinearDiag(diagData[termSpec.DataOffset:termSpec.DataOffset+slots], spec.LevelQ)
				if err != nil {
					return GroupedLinearTransformInfo{}, err
				}
				terms[termIdx] = GroupedLinearTerm{
					By:   termSpec.By,
					BS:   termSpec.BS,
					Poly: poly,
				}
			}
			groups[groupIdx] = GroupedLinearGroup{
				GS:    groupSpec.GS,
				Terms: terms,
			}
		}
		rows[rowIdx] = GroupedLinearRow{Groups: groups}
	}

	plan := &GroupedLinearTransform{
		LevelQ:          spec.LevelQ,
		LevelP:          levelP,
		LogRows:         0,
		LogCols:         ctx.params.LogMaxSlots(),
		OutputRotations: spec.OutputRotations,
		N1:              spec.N1,
		TRows:           spec.TRows,
		TCols:           spec.TCols,
		VBS:             make([][]int, len(spec.VBS)),
		Rows:            rows,
	}
	for i, values := range spec.VBS {
		plan.VBS[i] = normalizeOffsets(values)
	}

	return ctx.storeGroupedLinearTransform(plan), nil
}

func (ctx *Context) CreateLinearTransform(diagIdxs []int, diagData []float64, level int, bsgsRatio int) (LinearTransformInfo, error) {
	if level < 0 || level > ctx.params.MaxLevel() {
		return LinearTransformInfo{}, fmt.Errorf("invalid level %d: valid range is [0, %d]", level, ctx.params.MaxLevel())
	}

	slots := ctx.params.MaxSlots()
	if len(diagIdxs) == 0 {
		return LinearTransformInfo{}, fmt.Errorf("linear transform must contain at least one non-zero diagonal")
	}
	if len(diagData) != len(diagIdxs)*slots {
		return LinearTransformInfo{}, fmt.Errorf(
			"expected %d diagonal coefficients for %d diagonals and %d slots, got %d",
			len(diagIdxs)*slots,
			len(diagIdxs),
			slots,
			len(diagData),
		)
	}

	diagonals := make(ckkslintrans.Diagonals[float64], len(diagIdxs))
	for i, idx := range diagIdxs {
		start := i * slots
		stop := start + slots
		diagonals[idx] = diagData[start:stop]
	}

	ltParams := ckkslintrans.Parameters{
		DiagonalsIndexList:        diagonals.DiagonalsIndexList(),
		LevelQ:                    level,
		LevelP:                    ctx.params.MaxLevelP(),
		Scale:                     rlwe.NewScale(ctx.params.Q()[level]),
		LogDimensions:             ring.Dimensions{Rows: 0, Cols: ctx.params.LogMaxSlots()},
		LogBabyStepGiantStepRatio: bsgsLogRatio(bsgsRatio),
	}

	transform := ckkslintrans.NewTransformation(ctx.params, ltParams)
	if err := ckkslintrans.Encode(ctx.encoder, diagonals, transform); err != nil {
		return LinearTransformInfo{}, fmt.Errorf("encode linear transform: %w", err)
	}
	return ctx.storeLinearTransform(transform), nil
}

func (ctx *Context) EnsureLinearTransformKeys(transformHandles []uint64, extraRotations []int) (map[string]any, error) {
	galElSet := map[uint64]struct{}{}

	for _, handle := range transformHandles {
		transform, err := ctx.getLinearTransform(handle)
		if err != nil {
			return nil, err
		}
		for _, galEl := range transform.GaloisElements(ctx.params) {
			galElSet[galEl] = struct{}{}
		}
	}

	for _, offset := range normalizeOffsets(extraRotations) {
		galElSet[ctx.params.GaloisElementForRotation(offset)] = struct{}{}
	}

	galEls := make([]uint64, 0, len(galElSet))
	for galEl := range galElSet {
		galEls = append(galEls, galEl)
	}
	sort.Slice(galEls, func(i, j int) bool { return galEls[i] < galEls[j] })

	if err := ctx.ensureGaloisKeys(galEls); err != nil {
		return nil, err
	}
	ctx.rotationOffsets = mergeOffsets(ctx.rotationOffsets, extraRotations)
	return map[string]any{
		"transform_count": len(transformHandles),
		"rotation_count":  len(extraRotations),
		"galois_count":    len(galEls),
	}, nil
}

func (ctx *Context) EnsureGroupedLinearTransformKeys(handle uint64) (map[string]any, error) {
	plan, err := ctx.getGroupedLinearTransform(handle)
	if err != nil {
		return nil, err
	}

	rotations := make([]int, 0)
	for _, values := range plan.VBS {
		rotations = append(rotations, values...)
	}
	for _, row := range plan.Rows {
		for _, group := range row.Groups {
			rotations = append(rotations, group.GS)
		}
	}
	if plan.OutputRotations > 0 {
		offset := 1 << plan.LogCols
		for i := 0; i < plan.OutputRotations; i++ {
			offset >>= 1
			if offset > 0 {
				rotations = append(rotations, offset)
			}
		}
	}

	rotations = normalizeOffsets(rotations)
	if err := ctx.ensureRotationKeys(rotations); err != nil {
		return nil, err
	}
	return map[string]any{
		"grouped_transform_handle": handle,
		"rotation_count":           len(rotations),
	}, nil
}

func (ctx *Context) EvaluateLinearTransformsMany(ciphertextHandle uint64, transformHandles []uint64) (CiphertextBatchInfoWithStats, error) {
	if len(transformHandles) == 0 {
		return CiphertextBatchInfoWithStats{}, nil
	}

	ctIn, err := ctx.getCiphertext(ciphertextHandle)
	if err != nil {
		return CiphertextBatchInfoWithStats{}, err
	}

	transforms := make([]ckkslintrans.LinearTransformation, len(transformHandles))
	for i, handle := range transformHandles {
		transform, err := ctx.getLinearTransform(handle)
		if err != nil {
			return CiphertextBatchInfoWithStats{}, err
		}
		transforms[i] = transform
	}

	outs, err := ctx.linEvaluator.EvaluateManyNew(ctIn, transforms)
	if err != nil {
		return CiphertextBatchInfoWithStats{}, fmt.Errorf("evaluate linear transforms: %w", err)
	}

	infos := make([]CiphertextInfo, len(outs))
	for i, out := range outs {
		if err := ctx.evaluator.Rescale(out, out); err != nil {
			return CiphertextBatchInfoWithStats{}, fmt.Errorf("rescale linear transform output: %w", err)
		}
		infos[i] = ctx.storeCiphertext(out)
	}
	return CiphertextBatchInfoWithStats{
		Outputs: infos,
		Stats:   linearTransformBatchStats(transforms),
	}, nil
}

func (ctx *Context) prepareGroupedLinearTransform(ciphertextHandles []uint64, plan *GroupedLinearTransform) (*PreparedGroupedLinearTransform, error) {
	if len(ciphertextHandles) != plan.TCols {
		return nil, fmt.Errorf(
			"grouped linear transform expects %d ciphertexts, got %d",
			plan.TCols,
			len(ciphertextHandles),
		)
	}

	inputs := make([]*rlwe.Ciphertext, len(ciphertextHandles))
	levelQ := plan.LevelQ
	for i, handle := range ciphertextHandles {
		ct, err := ctx.getCiphertext(handle)
		if err != nil {
			return nil, err
		}
		inputs[i] = ct
		levelQ = min(levelQ, ct.Level())
	}
	levelP := plan.LevelP

	params := ctx.params.GetRLWEParameters()
	ringQP := params.RingQP().AtLevel(levelQ, levelP)
	ringQ := ringQP.RingQ
	ringP := ringQP.RingP
	pool := rlwe.NewPool(params.RingQP())

	prepared := make([]preparedGroupedLinearInput, len(inputs))
	ctx.observeRuntimeStats()
	for by, ct := range inputs {
		buffDecompQP := pool.AtLevel(levelQ, levelP).GetBuffDecompQP(*params, levelQ, levelP)
		ctx.linEvaluator.DecomposeNTT(levelQ, levelP, levelP+1, ct.Value[1], ct.IsNTT, buffDecompQP)
		preRot := map[int]*rlwe.Element[ringqp.Poly]{}
		if err := ctx.linEvaluator.PreRotatedCiphertextForDiagonalMatrixMultiplication(levelQ, levelP, ct, buffDecompQP, plan.VBS[by], preRot); err != nil {
			pool.AtLevel(levelQ, levelP).RecycleBuffDecompQP(buffDecompQP)
			return nil, fmt.Errorf("prepare grouped linear transform rotations: %w", err)
		}
		pool.AtLevel(levelQ, levelP).RecycleBuffDecompQP(buffDecompQP)

		ct0TimesP := ringQ.NewPoly()
		ct1TimesP := ringQ.NewPoly()
		ct0TimesP.CopyLvl(levelQ, ct.Value[0])
		ct1TimesP.CopyLvl(levelQ, ct.Value[1])
		ringQ.MulScalarBigint(ct0TimesP, ringP.ModulusAtLevel[levelP], ct0TimesP)
		ringQ.MulScalarBigint(ct1TimesP, ringP.ModulusAtLevel[levelP], ct1TimesP)

		prepared[by] = preparedGroupedLinearInput{
			ct:        ct,
			ct0TimesP: ct0TimesP,
			ct1TimesP: ct1TimesP,
			preRot:    preRot,
		}
		ctx.observeRuntimeStats()
	}

	ctx.observeRuntimeStats()
	return &PreparedGroupedLinearTransform{
		LevelQ:   levelQ,
		LevelP:   levelP,
		Inputs:   inputs,
		Prepared: prepared,
	}, nil
}

func (ctx *Context) evaluatePreparedGroupedLinearTransform(prepared *PreparedGroupedLinearTransform, plan *GroupedLinearTransform) (CiphertextBatchInfoWithStats, error) {
	if prepared == nil {
		return CiphertextBatchInfoWithStats{}, fmt.Errorf("prepared grouped linear transform is nil")
	}
	if len(prepared.Inputs) != plan.TCols {
		return CiphertextBatchInfoWithStats{}, fmt.Errorf(
			"grouped linear transform expects %d prepared ciphertexts, got %d",
			plan.TCols,
			len(prepared.Inputs),
		)
	}

	levelQ := prepared.LevelQ
	levelP := prepared.LevelP
	params := ctx.params.GetRLWEParameters()
	ringQP := params.RingQP().AtLevel(levelQ, levelP)
	ringQ := ringQP.RingQ
	ringP := ringQP.RingP
	pool := rlwe.NewPool(params.RingQP())

	outputs := make([]*rlwe.Ciphertext, plan.TRows)
	stats := groupedLinearTransformStats(plan)
	ctx.observeRuntimeStats()
	for rowIdx, row := range plan.Rows {
		opOut := rlwe.NewCiphertext(params, 1, levelQ)
		*opOut.MetaData = *prepared.Inputs[0].MetaData
		opOut.Scale = prepared.Inputs[0].Scale.Mul(rlwe.NewScale(ctx.params.Q()[levelQ]))

		poolQP := pool.AtLevel(levelQ, levelP)
		buffQP1 := poolQP.GetBuffPolyQP()
		defer poolQP.RecycleBuffPolyQP(buffQP1)
		buffQP2 := poolQP.GetBuffPolyQP()
		defer poolQP.RecycleBuffPolyQP(buffQP2)
		buffQP3 := poolQP.GetBuffPolyQP()
		defer poolQP.RecycleBuffPolyQP(buffQP3)
		buffQP4 := poolQP.GetBuffPolyQP()
		defer poolQP.RecycleBuffPolyQP(buffQP4)
		buffP1 := poolQP.PoolP.GetBuffPoly()
		defer poolQP.PoolP.RecycleBuffPoly(buffP1)
		buffP2 := poolQP.PoolP.GetBuffPoly()
		defer poolQP.PoolP.RecycleBuffPoly(buffP2)

		QiOverF := params.QiOverflowMargin(levelQ) >> 1
		PiOverF := params.PiOverflowMargin(levelP) >> 1

		cQP := &rlwe.Element[ringqp.Poly]{}
		cQP.Value = []ringqp.Poly{*buffQP3, *buffQP4}
		cQP.MetaData = &rlwe.MetaData{}
		cQP.IsNTT = true

		c0OutQP := ringqp.Poly{Q: opOut.Value[0], P: *buffP1}
		c1OutQP := ringqp.Poly{Q: opOut.Value[1], P: *buffP2}

		var cnt0 int
		for _, group := range row.Groups {
			tmp0QP := *buffQP1
			tmp1QP := *buffQP2
			tmp0QP.Q.Zero()
			tmp0QP.P.Zero()
			tmp1QP.Q.Zero()
			tmp1QP.P.Zero()

			var cnt1 int
			for _, term := range group.Terms {
				prep := prepared.Prepared[term.By]
				if term.BS == 0 {
					if cnt1 == 0 {
						ringQ.MulCoeffsMontgomeryLazy(term.Poly.Q, prep.ct0TimesP, tmp0QP.Q)
						ringQ.MulCoeffsMontgomeryLazy(term.Poly.Q, prep.ct1TimesP, tmp1QP.Q)
					} else {
						ringQ.MulCoeffsMontgomeryLazyThenAddLazy(term.Poly.Q, prep.ct0TimesP, tmp0QP.Q)
						ringQ.MulCoeffsMontgomeryLazyThenAddLazy(term.Poly.Q, prep.ct1TimesP, tmp1QP.Q)
					}
				} else {
					ct := prep.preRot[term.BS]
					if cnt1 == 0 {
						ringQP.MulCoeffsMontgomeryLazy(term.Poly, ct.Value[0], tmp0QP)
						ringQP.MulCoeffsMontgomeryLazy(term.Poly, ct.Value[1], tmp1QP)
					} else {
						ringQP.MulCoeffsMontgomeryLazyThenAddLazy(term.Poly, ct.Value[0], tmp0QP)
						ringQP.MulCoeffsMontgomeryLazyThenAddLazy(term.Poly, ct.Value[1], tmp1QP)
					}
				}

				if cnt1%QiOverF == QiOverF-1 {
					ringQ.Reduce(tmp0QP.Q, tmp0QP.Q)
					ringQ.Reduce(tmp1QP.Q, tmp1QP.Q)
				}
				if cnt1%PiOverF == PiOverF-1 {
					ringP.Reduce(tmp0QP.P, tmp0QP.P)
					ringP.Reduce(tmp1QP.P, tmp1QP.P)
				}
				cnt1++
			}

			if cnt1 == 0 {
				continue
			}
			if cnt1%QiOverF != 0 {
				ringQ.Reduce(tmp0QP.Q, tmp0QP.Q)
				ringQ.Reduce(tmp1QP.Q, tmp1QP.Q)
			}
			if cnt1%PiOverF != 0 {
				ringP.Reduce(tmp0QP.P, tmp0QP.P)
				ringP.Reduce(tmp1QP.P, tmp1QP.P)
			}

			if group.GS != 0 {
				ctx.linEvaluator.ModDownQPtoQNTT(levelQ, levelP, tmp1QP.Q, tmp1QP.P, tmp1QP.Q)

				galEl := params.GaloisElement(group.GS)
				evk, err := ctx.linEvaluator.CheckAndGetGaloisKey(galEl)
				if err != nil {
					return CiphertextBatchInfoWithStats{}, fmt.Errorf("grouped linear transform missing galois key for rotation %d: %w", group.GS, err)
				}
				if evk.LevelP() != levelP {
					return CiphertextBatchInfoWithStats{}, fmt.Errorf("grouped linear transform levelP mismatch for rotation %d", group.GS)
				}
				if err := ctx.linEvaluator.GadgetProductLazy(levelQ, tmp1QP.Q, &evk.GadgetCiphertext, cQP); err != nil {
					return CiphertextBatchInfoWithStats{}, fmt.Errorf("grouped linear transform gadget product: %w", err)
				}
				ringQP.Add(cQP.Value[0], tmp0QP, cQP.Value[0])

				rotIndex := ctx.linEvaluator.AutomorphismIndex(galEl)
				if cnt0 == 0 {
					ringQP.AutomorphismNTTWithIndex(cQP.Value[0], rotIndex, c0OutQP)
					ringQP.AutomorphismNTTWithIndex(cQP.Value[1], rotIndex, c1OutQP)
				} else {
					ringQP.AutomorphismNTTWithIndexThenAddLazy(cQP.Value[0], rotIndex, c0OutQP)
					ringQP.AutomorphismNTTWithIndexThenAddLazy(cQP.Value[1], rotIndex, c1OutQP)
				}
			} else {
				if cnt0 == 0 {
					c0OutQP.CopyLvl(levelQ, levelP, tmp0QP)
					c1OutQP.CopyLvl(levelQ, levelP, tmp1QP)
				} else {
					ringQP.AddLazy(c0OutQP, tmp0QP, c0OutQP)
					ringQP.AddLazy(c1OutQP, tmp1QP, c1OutQP)
				}
			}

			if cnt0%QiOverF == QiOverF-1 {
				ringQ.Reduce(opOut.Value[0], opOut.Value[0])
				ringQ.Reduce(opOut.Value[1], opOut.Value[1])
			}
			if cnt0%PiOverF == PiOverF-1 {
				ringP.Reduce(c0OutQP.P, c0OutQP.P)
				ringP.Reduce(c1OutQP.P, c1OutQP.P)
			}
			cnt0++
		}

		if cnt0 == 0 {
			return CiphertextBatchInfoWithStats{}, fmt.Errorf("grouped linear transform row %d is empty", rowIdx)
		}
		if cnt0%QiOverF != 0 {
			ringQ.Reduce(opOut.Value[0], opOut.Value[0])
			ringQ.Reduce(opOut.Value[1], opOut.Value[1])
		}
		if cnt0%PiOverF != 0 {
			ringP.Reduce(c0OutQP.P, c0OutQP.P)
			ringP.Reduce(c1OutQP.P, c1OutQP.P)
		}

		ctx.linEvaluator.ModDownQPtoQNTT(levelQ, levelP, opOut.Value[0], c0OutQP.P, opOut.Value[0])
		ctx.linEvaluator.ModDownQPtoQNTT(levelQ, levelP, opOut.Value[1], c1OutQP.P, opOut.Value[1])

		if err := ctx.evaluator.Rescale(opOut, opOut); err != nil {
			return CiphertextBatchInfoWithStats{}, fmt.Errorf("rescale grouped linear transform output: %w", err)
		}
		outputs[rowIdx] = opOut
		ctx.observeRuntimeStats()
	}

	if plan.OutputRotations > 0 {
		offset := 1 << plan.LogCols
		for i := range outputs {
			for step := 0; step < plan.OutputRotations; step++ {
				offset >>= 1
				if offset <= 0 {
					break
				}
				rotated, err := ctx.evaluator.RotateNew(outputs[i], offset)
				if err != nil {
					return CiphertextBatchInfoWithStats{}, fmt.Errorf("grouped linear transform output rotation: %w", err)
				}
				summed, err := ctx.evaluator.AddNew(outputs[i], rotated)
				if err != nil {
					return CiphertextBatchInfoWithStats{}, fmt.Errorf("grouped linear transform output add: %w", err)
				}
				outputs[i] = summed
				ctx.observeRuntimeStats()
			}
			offset = 1 << plan.LogCols
		}
	}

	infos := make([]CiphertextInfo, len(outputs))
	for i, out := range outputs {
		infos[i] = ctx.storeCiphertext(out)
	}
	ctx.observeRuntimeStats()
	return CiphertextBatchInfoWithStats{
		Outputs: infos,
		Stats:   stats,
	}, nil
}

func (ctx *Context) PrepareGroupedLinearTransformInputs(ciphertextHandles []uint64, groupedHandle uint64) (PreparedGroupedLinearTransformInfo, error) {
	plan, err := ctx.getGroupedLinearTransform(groupedHandle)
	if err != nil {
		return PreparedGroupedLinearTransformInfo{}, err
	}
	prepared, err := ctx.prepareGroupedLinearTransform(ciphertextHandles, plan)
	if err != nil {
		return PreparedGroupedLinearTransformInfo{}, err
	}
	return ctx.storePreparedGroupedLinearTransform(prepared), nil
}

func (ctx *Context) EvaluatePreparedGroupedLinearTransform(preparedHandle uint64, groupedHandle uint64) (CiphertextBatchInfoWithStats, error) {
	prepared, err := ctx.getPreparedGroupedLinearTransform(preparedHandle)
	if err != nil {
		return CiphertextBatchInfoWithStats{}, err
	}
	plan, err := ctx.getGroupedLinearTransform(groupedHandle)
	if err != nil {
		return CiphertextBatchInfoWithStats{}, err
	}
	return ctx.evaluatePreparedGroupedLinearTransform(prepared, plan)
}

func (ctx *Context) EvaluateGroupedLinearTransform(ciphertextHandles []uint64, groupedHandle uint64) (CiphertextBatchInfoWithStats, error) {
	plan, err := ctx.getGroupedLinearTransform(groupedHandle)
	if err != nil {
		return CiphertextBatchInfoWithStats{}, err
	}
	prepared, err := ctx.prepareGroupedLinearTransform(ciphertextHandles, plan)
	if err != nil {
		return CiphertextBatchInfoWithStats{}, err
	}
	return ctx.evaluatePreparedGroupedLinearTransform(prepared, plan)
}

func (ctx *Context) SaveLinearTransform(handle uint64, path string) (map[string]any, error) {
	transform, err := ctx.getLinearTransform(handle)
	if err != nil {
		return nil, err
	}
	diagIndices := make([]int, 0, len(transform.Vec))
	for diag := range transform.Vec {
		diagIndices = append(diagIndices, diag)
	}
	sort.Ints(diagIndices)
	diagPolys := make([][]byte, len(diagIndices))
	for i, diag := range diagIndices {
		data, err := transform.Vec[diag].MarshalBinary()
		if err != nil {
			return nil, fmt.Errorf("marshal linear transform diagonal %d: %w", diag, err)
		}
		diagPolys[i] = data
	}
	disk := linearTransformDisk{
		LevelQ:                    transform.LevelQ,
		LevelP:                    transform.LevelP,
		LogRows:                   transform.LogDimensions.Rows,
		LogCols:                   transform.LogDimensions.Cols,
		LogBabyStepGiantStepRatio: transform.LogBabyStepGiantStepRatio,
		DiagIndices:               diagIndices,
		DiagPolys:                 diagPolys,
	}
	file, err := os.Create(path)
	if err != nil {
		return nil, fmt.Errorf("create linear transform file %q: %w", path, err)
	}
	defer file.Close()
	if err := gob.NewEncoder(file).Encode(&disk); err != nil {
		return nil, fmt.Errorf("encode linear transform %q: %w", path, err)
	}
	return map[string]any{
		"path":       path,
		"handle":     handle,
		"diag_count": len(diagIndices),
	}, nil
}

func (ctx *Context) SaveGroupedLinearTransform(handle uint64, path string) (map[string]any, error) {
	plan, err := ctx.getGroupedLinearTransform(handle)
	if err != nil {
		return nil, err
	}

	termCount := 0
	header := groupedLinearTransformDiskHeader{
		LevelQ:          plan.LevelQ,
		LevelP:          plan.LevelP,
		LogRows:         plan.LogRows,
		LogCols:         plan.LogCols,
		OutputRotations: plan.OutputRotations,
		N1:              plan.N1,
		TRows:           plan.TRows,
		TCols:           plan.TCols,
		VBS:             make([][]int, len(plan.VBS)),
		RowCount:        len(plan.Rows),
	}
	for i, values := range plan.VBS {
		header.VBS[i] = copyInts(values)
	}

	file, err := os.Create(path)
	if err != nil {
		return nil, fmt.Errorf("create grouped linear transform file %q: %w", path, err)
	}
	defer file.Close()
	if _, err := file.Write([]byte(groupedLinearTransformStreamMagic)); err != nil {
		return nil, fmt.Errorf("write grouped linear transform header %q: %w", path, err)
	}
	enc := gob.NewEncoder(file)
	if err := enc.Encode(&header); err != nil {
		return nil, fmt.Errorf("encode grouped linear transform header %q: %w", path, err)
	}
	for rowIdx, row := range plan.Rows {
		rowHeader := groupedLinearRowDiskHeader{GroupCount: len(row.Groups)}
		if err := enc.Encode(&rowHeader); err != nil {
			return nil, fmt.Errorf("encode grouped linear transform row %d header %q: %w", rowIdx, path, err)
		}
		for groupIdx, group := range row.Groups {
			groupHeader := groupedLinearGroupDiskHeader{
				GS:        group.GS,
				TermCount: len(group.Terms),
			}
			if err := enc.Encode(&groupHeader); err != nil {
				return nil, fmt.Errorf("encode grouped linear transform row %d group %d header %q: %w", rowIdx, groupIdx, path, err)
			}
			for termIdx, term := range group.Terms {
				data, err := term.Poly.MarshalBinary()
				if err != nil {
					return nil, fmt.Errorf("marshal grouped linear transform row %d group %d term %d: %w", rowIdx, groupIdx, termIdx, err)
				}
				termDisk := groupedLinearTermDisk{
					By:   term.By,
					BS:   term.BS,
					Poly: data,
				}
				if err := enc.Encode(&termDisk); err != nil {
					return nil, fmt.Errorf("encode grouped linear transform row %d group %d term %d %q: %w", rowIdx, groupIdx, termIdx, path, err)
				}
				termCount++
			}
		}
	}
	return map[string]any{
		"path":       path,
		"handle":     handle,
		"term_count": termCount,
	}, nil
}

func (ctx *Context) LoadLinearTransform(path string) (LinearTransformInfo, error) {
	file, err := os.Open(path)
	if err != nil {
		return LinearTransformInfo{}, fmt.Errorf("open linear transform file %q: %w", path, err)
	}
	defer file.Close()

	var disk linearTransformDisk
	if err := gob.NewDecoder(file).Decode(&disk); err != nil {
		return LinearTransformInfo{}, fmt.Errorf("decode linear transform %q: %w", path, err)
	}
	if len(disk.DiagIndices) != len(disk.DiagPolys) {
		return LinearTransformInfo{}, fmt.Errorf("mismatched linear transform payload in %q", path)
	}

	ltParams := ckkslintrans.Parameters{
		DiagonalsIndexList:        append([]int(nil), disk.DiagIndices...),
		LevelQ:                    disk.LevelQ,
		LevelP:                    disk.LevelP,
		Scale:                     rlwe.NewScale(ctx.params.Q()[disk.LevelQ]),
		LogDimensions:             ring.Dimensions{Rows: disk.LogRows, Cols: disk.LogCols},
		LogBabyStepGiantStepRatio: disk.LogBabyStepGiantStepRatio,
	}
	transform := ckkslintrans.NewTransformation(ctx.params, ltParams)
	for i, diag := range disk.DiagIndices {
		poly := ringqp.Poly{}
		if err := poly.UnmarshalBinary(disk.DiagPolys[i]); err != nil {
			return LinearTransformInfo{}, fmt.Errorf("unmarshal linear transform diagonal %d from %q: %w", diag, path, err)
		}
		transform.Vec[diag] = poly
	}
	return ctx.storeLinearTransform(transform), nil
}

func (ctx *Context) LoadGroupedLinearTransform(path string) (GroupedLinearTransformInfo, error) {
	file, err := os.Open(path)
	if err != nil {
		return GroupedLinearTransformInfo{}, fmt.Errorf("open grouped linear transform file %q: %w", path, err)
	}
	defer file.Close()

	magic := make([]byte, len(groupedLinearTransformStreamMagic))
	if _, err := io.ReadFull(file, magic); err == nil && string(magic) == groupedLinearTransformStreamMagic {
		dec := gob.NewDecoder(file)
		var header groupedLinearTransformDiskHeader
		if err := dec.Decode(&header); err != nil {
			return GroupedLinearTransformInfo{}, fmt.Errorf("decode grouped linear transform header %q: %w", path, err)
		}

		rows := make([]GroupedLinearRow, header.RowCount)
		for rowIdx := 0; rowIdx < header.RowCount; rowIdx++ {
			var rowHeader groupedLinearRowDiskHeader
			if err := dec.Decode(&rowHeader); err != nil {
				return GroupedLinearTransformInfo{}, fmt.Errorf("decode grouped linear transform row %d header %q: %w", rowIdx, path, err)
			}
			groups := make([]GroupedLinearGroup, rowHeader.GroupCount)
			for groupIdx := 0; groupIdx < rowHeader.GroupCount; groupIdx++ {
				var groupHeader groupedLinearGroupDiskHeader
				if err := dec.Decode(&groupHeader); err != nil {
					return GroupedLinearTransformInfo{}, fmt.Errorf("decode grouped linear transform row %d group %d header %q: %w", rowIdx, groupIdx, path, err)
				}
				terms := make([]GroupedLinearTerm, groupHeader.TermCount)
				for termIdx := 0; termIdx < groupHeader.TermCount; termIdx++ {
					var termDisk groupedLinearTermDisk
					if err := dec.Decode(&termDisk); err != nil {
						return GroupedLinearTransformInfo{}, fmt.Errorf("decode grouped linear transform row %d group %d term %d %q: %w", rowIdx, groupIdx, termIdx, path, err)
					}
					poly := ringqp.Poly{}
					if err := poly.UnmarshalBinary(termDisk.Poly); err != nil {
						return GroupedLinearTransformInfo{}, fmt.Errorf(
							"unmarshal grouped linear transform row %d group %d term %d from %q: %w",
							rowIdx,
							groupIdx,
							termIdx,
							path,
							err,
						)
					}
					terms[termIdx] = GroupedLinearTerm{
						By:   termDisk.By,
						BS:   termDisk.BS,
						Poly: poly,
					}
				}
				groups[groupIdx] = GroupedLinearGroup{
					GS:    groupHeader.GS,
					Terms: terms,
				}
			}
			rows[rowIdx] = GroupedLinearRow{Groups: groups}
		}

		plan := &GroupedLinearTransform{
			LevelQ:          header.LevelQ,
			LevelP:          header.LevelP,
			LogRows:         header.LogRows,
			LogCols:         header.LogCols,
			OutputRotations: header.OutputRotations,
			N1:              header.N1,
			TRows:           header.TRows,
			TCols:           header.TCols,
			VBS:             make([][]int, len(header.VBS)),
			Rows:            rows,
		}
		for i, values := range header.VBS {
			plan.VBS[i] = copyInts(values)
		}
		return ctx.storeGroupedLinearTransform(plan), nil
	}
	if _, err := file.Seek(0, 0); err != nil {
		return GroupedLinearTransformInfo{}, fmt.Errorf("seek grouped linear transform file %q: %w", path, err)
	}

	var disk groupedLinearTransformDisk
	if err := gob.NewDecoder(file).Decode(&disk); err != nil {
		return GroupedLinearTransformInfo{}, fmt.Errorf("decode grouped linear transform %q: %w", path, err)
	}

	rows := make([]GroupedLinearRow, len(disk.Rows))
	for rowIdx, rowDisk := range disk.Rows {
		groups := make([]GroupedLinearGroup, len(rowDisk.Groups))
		for groupIdx, groupDisk := range rowDisk.Groups {
			terms := make([]GroupedLinearTerm, len(groupDisk.Terms))
			for termIdx, termDisk := range groupDisk.Terms {
				poly := ringqp.Poly{}
				if err := poly.UnmarshalBinary(termDisk.Poly); err != nil {
					return GroupedLinearTransformInfo{}, fmt.Errorf(
						"unmarshal grouped linear transform row %d group %d term %d from %q: %w",
						rowIdx,
						groupIdx,
						termIdx,
						path,
						err,
					)
				}
				terms[termIdx] = GroupedLinearTerm{
					By:   termDisk.By,
					BS:   termDisk.BS,
					Poly: poly,
				}
			}
			groups[groupIdx] = GroupedLinearGroup{
				GS:    groupDisk.GS,
				Terms: terms,
			}
		}
		rows[rowIdx] = GroupedLinearRow{Groups: groups}
	}

	plan := &GroupedLinearTransform{
		LevelQ:          disk.LevelQ,
		LevelP:          disk.LevelP,
		LogRows:         disk.LogRows,
		LogCols:         disk.LogCols,
		OutputRotations: disk.OutputRotations,
		N1:              disk.N1,
		TRows:           disk.TRows,
		TCols:           disk.TCols,
		VBS:             make([][]int, len(disk.VBS)),
		Rows:            rows,
	}
	for i, values := range disk.VBS {
		plan.VBS[i] = copyInts(values)
	}
	return ctx.storeGroupedLinearTransform(plan), nil
}
