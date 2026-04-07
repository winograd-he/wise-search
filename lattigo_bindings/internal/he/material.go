package he

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	ckkslintrans "github.com/tuneinsight/lattigo/v6/circuits/ckks/lintrans"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

const (
	secretKeyFile     = "secret_key.bin"
	publicKeyFile     = "public_key.bin"
	evalKeysFile      = "evaluation_keys.bin"
	bootstrapKeysFile = "bootstrap_keys.bin"
)

func writeBinaryFile(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

func readBinaryFile(path string) ([]byte, error) {
	return os.ReadFile(path)
}

func (ctx *Context) rebuildEvaluators() {
	ctx.encryptor = rlwe.NewEncryptor(ctx.params, ctx.pk)
	ctx.decryptor = rlwe.NewDecryptor(ctx.params, ctx.sk)
	ctx.evaluator = ckks.NewEvaluator(ctx.params, ctx.evaluationKeys)
	ctx.linEvaluator = ckkslintrans.NewEvaluator(ctx.evaluator.WithKey(ctx.evaluationKeys))
	ctx.bootstrapper = nil
}

func (ctx *Context) SaveContextMaterial(dir string) (map[string]any, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("create context material dir %q: %w", dir, err)
	}

	skData, err := ctx.sk.MarshalBinary()
	if err != nil {
		return nil, fmt.Errorf("marshal secret key: %w", err)
	}
	if err := writeBinaryFile(filepath.Join(dir, secretKeyFile), skData); err != nil {
		return nil, fmt.Errorf("write secret key: %w", err)
	}

	pkData, err := ctx.pk.MarshalBinary()
	if err != nil {
		return nil, fmt.Errorf("marshal public key: %w", err)
	}
	if err := writeBinaryFile(filepath.Join(dir, publicKeyFile), pkData); err != nil {
		return nil, fmt.Errorf("write public key: %w", err)
	}

	evkData, err := ctx.evaluationKeys.MarshalBinary()
	if err != nil {
		return nil, fmt.Errorf("marshal evaluation keys: %w", err)
	}
	if err := writeBinaryFile(filepath.Join(dir, evalKeysFile), evkData); err != nil {
		return nil, fmt.Errorf("write evaluation keys: %w", err)
	}

	hasBootstrapKeys := false
	if ctx.bootstrapKeys != nil {
		btpData, err := ctx.bootstrapKeys.MarshalBinary()
		if err != nil {
			return nil, fmt.Errorf("marshal bootstrap keys: %w", err)
		}
		if err := writeBinaryFile(filepath.Join(dir, bootstrapKeysFile), btpData); err != nil {
			return nil, fmt.Errorf("write bootstrap keys: %w", err)
		}
		hasBootstrapKeys = true
	}

	return map[string]any{
		"dir":                dir,
		"rotation_key_count": len(ctx.evaluationKeys.GaloisKeys),
		"bootstrap_enabled":  ctx.bootstrapParams != nil,
		"bootstrap_keys":     hasBootstrapKeys,
	}, nil
}

func (ctx *Context) LoadContextMaterial(dir string) (map[string]any, error) {
	skData, err := readBinaryFile(filepath.Join(dir, secretKeyFile))
	if err != nil {
		return nil, fmt.Errorf("read secret key: %w", err)
	}
	sk := rlwe.NewSecretKey(ctx.params)
	if err := sk.UnmarshalBinary(skData); err != nil {
		return nil, fmt.Errorf("unmarshal secret key: %w", err)
	}

	pkData, err := readBinaryFile(filepath.Join(dir, publicKeyFile))
	if err != nil {
		return nil, fmt.Errorf("read public key: %w", err)
	}
	pk := rlwe.NewPublicKey(ctx.params)
	if err := pk.UnmarshalBinary(pkData); err != nil {
		return nil, fmt.Errorf("unmarshal public key: %w", err)
	}

	evkData, err := readBinaryFile(filepath.Join(dir, evalKeysFile))
	if err != nil {
		return nil, fmt.Errorf("read evaluation keys: %w", err)
	}
	evk := &rlwe.MemEvaluationKeySet{}
	if err := evk.UnmarshalBinary(evkData); err != nil {
		return nil, fmt.Errorf("unmarshal evaluation keys: %w", err)
	}

	ctx.sk = sk
	ctx.pk = pk
	ctx.evaluationKeys = evk

	btpPath := filepath.Join(dir, bootstrapKeysFile)
	if _, err := os.Stat(btpPath); err == nil {
		data, err := readBinaryFile(btpPath)
		if err != nil {
			return nil, fmt.Errorf("read bootstrap keys: %w", err)
		}
		btpKeys := &bootstrapping.EvaluationKeys{}
		if err := btpKeys.UnmarshalBinary(data); err != nil {
			return nil, fmt.Errorf("unmarshal bootstrap keys: %w", err)
		}
		ctx.bootstrapKeys = btpKeys
	} else if os.IsNotExist(err) {
		ctx.bootstrapKeys = nil
	} else {
		return nil, fmt.Errorf("stat bootstrap keys: %w", err)
	}

	ctx.rebuildEvaluators()
	return map[string]any{
		"dir":                dir,
		"rotation_key_count": len(ctx.evaluationKeys.GaloisKeys),
		"bootstrap_keys":     ctx.bootstrapKeys != nil,
	}, nil
}
