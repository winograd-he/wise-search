package he

import (
	"fmt"
	"sync"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	ckkslintrans "github.com/tuneinsight/lattigo/v6/circuits/ckks/lintrans"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type Context struct {
	cfg              InitConfig
	params           ckks.Parameters
	encoder          *ckks.Encoder
	encryptor        *rlwe.Encryptor
	decryptor        *rlwe.Decryptor
	kgen             *rlwe.KeyGenerator
	sk               *rlwe.SecretKey
	pk               *rlwe.PublicKey
	evaluationKeys   *rlwe.MemEvaluationKeySet
	evaluator        *ckks.Evaluator
	linEvaluator     *ckkslintrans.Evaluator
	bootstrapMu      sync.Mutex
	bootstrapParams  *bootstrapping.Parameters
	bootstrapKeys    *bootstrapping.EvaluationKeys
	bootstrapper     *bootstrapping.Evaluator
	rotationOffsets  []int
	ltMu             sync.RWMutex
	nextLTID         uint64
	linearTransforms map[uint64]ckkslintrans.LinearTransformation
	gltMu            sync.RWMutex
	nextGLTID        uint64
	groupedLintrans  map[uint64]*GroupedLinearTransform
	pgltMu           sync.RWMutex
	nextPGLTID       uint64
	preparedGrouped  map[uint64]*PreparedGroupedLinearTransform

	ptMu         sync.RWMutex
	nextPtID     uint64
	plaintexts   map[uint64]*rlwe.Plaintext
	ctMu         sync.RWMutex
	nextCtID     uint64
	ciphertexts  map[uint64]*rlwe.Ciphertext
	rtMu         sync.Mutex
	runtimeStats RuntimeStats
}

type ContextInfo struct {
	Handle           uint64 `json:"handle"`
	Scheme           string `json:"scheme"`
	LogN             int    `json:"log_n"`
	MaxLevel         int    `json:"max_level"`
	MaxSlots         int    `json:"max_slots"`
	RingType         string `json:"ring_type"`
	RotationOffsets  []int  `json:"rotation_offsets"`
	BootstrapEnabled bool   `json:"bootstrap_enabled"`
	BootstrapDepth   int    `json:"bootstrap_depth,omitempty"`
}

type CiphertextInfo struct {
	Handle uint64  `json:"handle"`
	Level  int     `json:"level"`
	Degree int     `json:"degree"`
	Slots  int     `json:"slots"`
	Scale  float64 `json:"scale"`
}

type PlaintextInfo struct {
	Handle uint64  `json:"handle"`
	Level  int     `json:"level"`
	Slots  int     `json:"slots"`
	Scale  float64 `json:"scale"`
}

func NewContext(cfg InitConfig) (*Context, error) {
	if err := cfg.normalize(); err != nil {
		return nil, err
	}

	paramsLiteral, err := cfg.CKKS.parametersLiteral()
	if err != nil {
		return nil, err
	}

	params, err := ckks.NewParametersFromLiteral(paramsLiteral)
	if err != nil {
		return nil, fmt.Errorf("failed to create CKKS parameters: %w", err)
	}

	kgen := rlwe.NewKeyGenerator(params)
	sk, pk := kgen.GenKeyPairNew()

	evaluationKeys, err := newEvaluationKeySet(params, kgen, sk, nil)
	if err != nil {
		return nil, err
	}

	ctx := &Context{
		cfg:              cfg,
		params:           params,
		encoder:          ckks.NewEncoder(params),
		encryptor:        rlwe.NewEncryptor(params, pk),
		decryptor:        rlwe.NewDecryptor(params, sk),
		kgen:             kgen,
		sk:               sk,
		pk:               pk,
		evaluationKeys:   evaluationKeys,
		evaluator:        ckks.NewEvaluator(params, evaluationKeys),
		nextLTID:         1,
		linearTransforms: make(map[uint64]ckkslintrans.LinearTransformation),
		nextGLTID:        1,
		groupedLintrans:  make(map[uint64]*GroupedLinearTransform),
		nextPGLTID:       1,
		preparedGrouped:  make(map[uint64]*PreparedGroupedLinearTransform),
		nextPtID:         1,
		plaintexts:       make(map[uint64]*rlwe.Plaintext),
		nextCtID:         1,
		ciphertexts:      make(map[uint64]*rlwe.Ciphertext),
	}
	ctx.linEvaluator = ckkslintrans.NewEvaluator(ctx.evaluator.WithKey(ctx.evaluationKeys))

	if cfg.bootstrapEnabled() {
		btpParams, err := bootstrapping.NewParametersFromLiteral(params, cfg.Bootstrap.parametersLiteral())
		if err != nil {
			return nil, fmt.Errorf("failed to create bootstrapping parameters: %w", err)
		}
		ctx.bootstrapParams = &btpParams
	}

	return ctx, nil
}

func (ctx *Context) Close() {
	ctx.ptMu.Lock()
	defer ctx.ptMu.Unlock()
	ctx.plaintexts = make(map[uint64]*rlwe.Plaintext)
	ctx.nextPtID = 1
	ctx.ctMu.Lock()
	defer ctx.ctMu.Unlock()
	ctx.ciphertexts = make(map[uint64]*rlwe.Ciphertext)
	ctx.nextCtID = 1
	ctx.ltMu.Lock()
	defer ctx.ltMu.Unlock()
	ctx.linearTransforms = make(map[uint64]ckkslintrans.LinearTransformation)
	ctx.nextLTID = 1
	ctx.gltMu.Lock()
	defer ctx.gltMu.Unlock()
	ctx.groupedLintrans = make(map[uint64]*GroupedLinearTransform)
	ctx.nextGLTID = 1
	ctx.pgltMu.Lock()
	defer ctx.pgltMu.Unlock()
	ctx.preparedGrouped = make(map[uint64]*PreparedGroupedLinearTransform)
	ctx.nextPGLTID = 1
}

func (ctx *Context) Info(handle uint64) ContextInfo {
	info := ContextInfo{
		Handle:           handle,
		Scheme:           ctx.cfg.Scheme,
		LogN:             ctx.params.LogN(),
		MaxLevel:         ctx.params.MaxLevel(),
		MaxSlots:         ctx.params.MaxSlots(),
		RingType:         ctx.params.RingType().String(),
		RotationOffsets:  copyInts(ctx.rotationOffsets),
		BootstrapEnabled: ctx.bootstrapParams != nil,
	}

	if ctx.bootstrapParams != nil {
		info.BootstrapDepth = ctx.bootstrapParams.Depth()
	}

	return info
}

func (ctx *Context) ensureBootstrapper() error {
	if ctx.bootstrapper != nil {
		return nil
	}
	if ctx.bootstrapParams == nil {
		return fmt.Errorf("bootstrap is not enabled on this context")
	}

	ctx.bootstrapMu.Lock()
	defer ctx.bootstrapMu.Unlock()

	if ctx.bootstrapper != nil {
		return nil
	}

	if ctx.bootstrapKeys == nil {
		btpKeys, _, err := ctx.bootstrapParams.GenEvaluationKeys(ctx.sk)
		if err != nil {
			return fmt.Errorf("failed to generate bootstrapping evaluation keys: %w", err)
		}
		ctx.bootstrapKeys = btpKeys
	}

	bootstrapper, err := bootstrapping.NewEvaluator(*ctx.bootstrapParams, ctx.bootstrapKeys)
	if err != nil {
		return fmt.Errorf("failed to create bootstrapper: %w", err)
	}

	ctx.bootstrapper = bootstrapper
	return nil
}

func (ctx *Context) ensureRotationKeys(offsets []int) error {
	offsets = normalizeOffsets(offsets)
	if len(offsets) == 0 {
		return nil
	}

	galEls := make([]uint64, 0, len(offsets))
	for _, offset := range offsets {
		galEls = append(galEls, ctx.params.GaloisElementForRotation(offset))
	}
	if err := ctx.ensureGaloisKeys(galEls); err != nil {
		return err
	}
	ctx.rotationOffsets = mergeOffsets(ctx.rotationOffsets, offsets)
	return nil
}

func (ctx *Context) ensureGaloisKeys(galEls []uint64) error {
	if len(galEls) == 0 {
		return nil
	}

	missingGalEls := make([]uint64, 0, len(galEls))
	for _, galEl := range galEls {
		if _, ok := ctx.evaluationKeys.GaloisKeys[galEl]; ok {
			continue
		}
		missingGalEls = append(missingGalEls, galEl)
	}

	if len(missingGalEls) == 0 {
		return nil
	}

	if ctx.evaluationKeys.GaloisKeys == nil {
		ctx.evaluationKeys.GaloisKeys = map[uint64]*rlwe.GaloisKey{}
	}
	for _, galoisKey := range ctx.kgen.GenGaloisKeysNew(missingGalEls, ctx.sk) {
		ctx.evaluationKeys.GaloisKeys[galoisKey.GaloisElement] = galoisKey
	}
	ctx.evaluator = ckks.NewEvaluator(ctx.params, ctx.evaluationKeys)
	ctx.linEvaluator = ckkslintrans.NewEvaluator(ctx.evaluator.WithKey(ctx.evaluationKeys))
	return nil
}

func newEvaluationKeySet(params ckks.Parameters, kgen *rlwe.KeyGenerator, sk *rlwe.SecretKey, offsets []int) (*rlwe.MemEvaluationKeySet, error) {
	relinKey := kgen.GenRelinearizationKeyNew(sk)

	galEls := make([]uint64, 0, len(offsets))
	seen := map[uint64]struct{}{}
	for _, offset := range normalizeOffsets(offsets) {
		galEl := params.GaloisElementForRotation(offset)
		if _, ok := seen[galEl]; ok {
			continue
		}
		seen[galEl] = struct{}{}
		galEls = append(galEls, galEl)
	}

	return rlwe.NewMemEvaluationKeySet(relinKey, kgen.GenGaloisKeysNew(galEls, sk)...), nil
}

func (ctx *Context) encryptAtLevel(values []float64, level int) (*rlwe.Ciphertext, error) {
	if level < 0 || level > ctx.params.MaxLevel() {
		return nil, fmt.Errorf("invalid level %d: valid range is [0, %d]", level, ctx.params.MaxLevel())
	}
	plaintext, err := ctx.encodePlainAtLevel(values, level)
	if err != nil {
		return nil, err
	}
	ct, err := ctx.encryptor.EncryptNew(plaintext)
	if err != nil {
		return nil, fmt.Errorf("encrypt plaintext: %w", err)
	}
	return ct, nil
}

func (ctx *Context) encodePlainAtLevel(values []float64, level int) (*rlwe.Plaintext, error) {
	if level < 0 || level > ctx.params.MaxLevel() {
		return nil, fmt.Errorf("invalid level %d: valid range is [0, %d]", level, ctx.params.MaxLevel())
	}
	plaintext := ckks.NewPlaintext(ctx.params, level)
	if err := ctx.encoder.Encode(values, plaintext); err != nil {
		return nil, fmt.Errorf("encode plaintext: %w", err)
	}
	return plaintext, nil
}

func (ctx *Context) storePlaintext(pt *rlwe.Plaintext) uint64 {
	ctx.ptMu.Lock()
	handle := ctx.nextPtID
	ctx.nextPtID++
	ctx.plaintexts[handle] = pt
	ctx.ptMu.Unlock()
	ctx.observeRuntimeStats()
	return handle
}

func (ctx *Context) getPlaintext(handle uint64) (*rlwe.Plaintext, error) {
	ctx.ptMu.RLock()
	defer ctx.ptMu.RUnlock()

	pt, ok := ctx.plaintexts[handle]
	if !ok {
		return nil, fmt.Errorf("unknown plaintext handle: %d", handle)
	}
	return pt, nil
}

func (ctx *Context) deletePlaintext(handle uint64) error {
	ctx.ptMu.Lock()
	if _, ok := ctx.plaintexts[handle]; !ok {
		ctx.ptMu.Unlock()
		return fmt.Errorf("unknown plaintext handle: %d", handle)
	}
	delete(ctx.plaintexts, handle)
	ctx.ptMu.Unlock()
	ctx.observeRuntimeStats()
	return nil
}

func (ctx *Context) storeCiphertext(ct *rlwe.Ciphertext) CiphertextInfo {
	ctx.ctMu.Lock()
	handle := ctx.nextCtID
	ctx.nextCtID++
	ctx.ciphertexts[handle] = ct
	info := ctx.cipherInfo(handle, ct)
	ctx.ctMu.Unlock()
	ctx.observeRuntimeStats()
	return info
}

func (ctx *Context) getCiphertext(handle uint64) (*rlwe.Ciphertext, error) {
	ctx.ctMu.RLock()
	defer ctx.ctMu.RUnlock()

	ct, ok := ctx.ciphertexts[handle]
	if !ok {
		return nil, fmt.Errorf("unknown ciphertext handle: %d", handle)
	}
	return ct, nil
}

func (ctx *Context) deleteCiphertext(handle uint64) error {
	ctx.ctMu.Lock()
	if _, ok := ctx.ciphertexts[handle]; !ok {
		ctx.ctMu.Unlock()
		return fmt.Errorf("unknown ciphertext handle: %d", handle)
	}
	delete(ctx.ciphertexts, handle)
	ctx.ctMu.Unlock()
	ctx.observeRuntimeStats()
	return nil
}

func (ctx *Context) cipherInfo(handle uint64, ct *rlwe.Ciphertext) CiphertextInfo {
	return CiphertextInfo{
		Handle: handle,
		Level:  ct.Level(),
		Degree: ct.Degree(),
		Slots:  ct.Slots(),
		Scale:  ct.Scale.Float64(),
	}
}

func (ctx *Context) CiphertextInfo(handle uint64) (CiphertextInfo, error) {
	ct, err := ctx.getCiphertext(handle)
	if err != nil {
		return CiphertextInfo{}, err
	}
	return ctx.cipherInfo(handle, ct), nil
}
