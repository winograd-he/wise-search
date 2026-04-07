package he

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type InitConfig struct {
	Scheme    string           `json:"scheme"`
	CKKS      CKKSConfig       `json:"ckks"`
	Bootstrap *BootstrapConfig `json:"bootstrap,omitempty"`
}

type CKKSConfig struct {
	LogN            int    `json:"log_n"`
	LogQ            []int  `json:"log_q"`
	LogP            []int  `json:"log_p,omitempty"`
	LogDefaultScale int    `json:"log_default_scale"`
	RingType        string `json:"ring_type,omitempty"`
}

type BootstrapConfig struct {
	Enabled               bool  `json:"enabled"`
	LogN                  *int  `json:"log_n,omitempty"`
	LogP                  []int `json:"log_p,omitempty"`
	LogSlots              *int  `json:"log_slots,omitempty"`
	EphemeralSecretWeight *int  `json:"ephemeral_secret_weight,omitempty"`
}

func (cfg *InitConfig) UnmarshalJSON(data []byte) error {
	raw := map[string]json.RawMessage{}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}

	if _, err := decodeAnyInto(raw, []string{"scheme", "Scheme"}, &cfg.Scheme); err != nil {
		return err
	}
	if _, err := decodeAnyInto(raw, []string{"ckks", "CKKS"}, &cfg.CKKS); err != nil {
		return err
	}

	var bootstrap BootstrapConfig
	var bootstrapSet bool

	if ok, err := decodeAnyInto(raw, []string{"bootstrap", "Bootstrap"}, &bootstrap); err != nil {
		return err
	} else if ok {
		bootstrapSet = true
	}

	var bootParams BootstrapConfig
	if ok, err := decodeAnyInto(raw, []string{"boot_params", "bootParams", "BootParams"}, &bootParams); err != nil {
		return err
	} else if ok {
		if !bootstrapSet {
			bootstrap = bootParams
		} else {
			bootstrap.mergeFrom(bootParams)
		}
		bootstrapSet = true
	}

	if bootstrapSet {
		cfg.Bootstrap = &bootstrap
	}

	return nil
}

func (cfg *CKKSConfig) UnmarshalJSON(data []byte) error {
	raw := map[string]json.RawMessage{}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}

	if _, err := decodeAnyInto(raw, []string{"log_n", "logN", "LogN"}, &cfg.LogN); err != nil {
		return err
	}
	if _, err := decodeAnyInto(raw, []string{"log_q", "logQ", "LogQ"}, &cfg.LogQ); err != nil {
		return err
	}
	if _, err := decodeAnyInto(raw, []string{"log_p", "logP", "LogP"}, &cfg.LogP); err != nil {
		return err
	}
	if _, err := decodeAnyInto(raw, []string{"log_default_scale", "logDefaultScale", "LogDefaultScale"}, &cfg.LogDefaultScale); err != nil {
		return err
	}
	if _, err := decodeAnyInto(raw, []string{"ring_type", "ringType", "RingType"}, &cfg.RingType); err != nil {
		return err
	}

	return nil
}

func (cfg *BootstrapConfig) UnmarshalJSON(data []byte) error {
	raw := map[string]json.RawMessage{}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}

	if _, err := decodeAnyInto(raw, []string{"enabled", "Enabled"}, &cfg.Enabled); err != nil {
		return err
	}
	if _, err := decodeAnyInto(raw, []string{"log_n", "logN", "LogN"}, &cfg.LogN); err != nil {
		return err
	}
	if _, err := decodeAnyInto(raw, []string{"log_p", "logP", "LogP"}, &cfg.LogP); err != nil {
		return err
	}
	if _, err := decodeAnyInto(raw, []string{"log_slots", "logSlots", "LogSlots"}, &cfg.LogSlots); err != nil {
		return err
	}
	if _, err := decodeAnyInto(raw, []string{"ephemeral_secret_weight", "ephemeralSecretWeight", "EphemeralSecretWeight"}, &cfg.EphemeralSecretWeight); err != nil {
		return err
	}

	return nil
}

func (cfg *InitConfig) normalize() error {
	if strings.TrimSpace(cfg.Scheme) == "" {
		cfg.Scheme = "ckks"
	}

	if !strings.EqualFold(cfg.Scheme, "ckks") {
		return fmt.Errorf("unsupported scheme %q: only ckks is implemented", cfg.Scheme)
	}

	if err := cfg.CKKS.validate(); err != nil {
		return err
	}

	if cfg.Bootstrap != nil {
		cfg.Bootstrap.normalize(cfg.CKKS.LogN)
	}

	return nil
}

func (cfg InitConfig) bootstrapEnabled() bool {
	return cfg.Bootstrap != nil && (cfg.Bootstrap.Enabled || cfg.Bootstrap.hasParameters())
}

func (cfg CKKSConfig) validate() error {
	if cfg.LogN == 0 {
		return fmt.Errorf("ckks.log_n is required")
	}
	if len(cfg.LogQ) == 0 {
		return fmt.Errorf("ckks.log_q is required")
	}
	if cfg.LogDefaultScale == 0 {
		return fmt.Errorf("ckks.log_default_scale is required")
	}
	return nil
}

func (cfg CKKSConfig) parametersLiteral() (ckks.ParametersLiteral, error) {
	ringType, err := parseRingType(cfg.RingType)
	if err != nil {
		return ckks.ParametersLiteral{}, err
	}

	return ckks.ParametersLiteral{
		LogN:            cfg.LogN,
		LogQ:            cfg.LogQ,
		LogP:            cfg.LogP,
		LogDefaultScale: cfg.LogDefaultScale,
		RingType:        ringType,
	}, nil
}

func (cfg *BootstrapConfig) normalize(residualLogN int) {
	if cfg == nil {
		return
	}

	if cfg.hasParameters() {
		cfg.Enabled = true
	}
	if !cfg.Enabled {
		return
	}
	if cfg.LogN == nil {
		v := residualLogN
		cfg.LogN = &v
	}
}

func (cfg BootstrapConfig) hasParameters() bool {
	return cfg.LogN != nil || len(cfg.LogP) > 0 || cfg.LogSlots != nil || cfg.EphemeralSecretWeight != nil
}

func (cfg *BootstrapConfig) mergeFrom(other BootstrapConfig) {
	if other.Enabled {
		cfg.Enabled = true
	}
	if other.LogN != nil {
		cfg.LogN = other.LogN
	}
	if len(other.LogP) > 0 {
		cfg.LogP = copyInts(other.LogP)
	}
	if other.LogSlots != nil {
		cfg.LogSlots = other.LogSlots
	}
	if other.EphemeralSecretWeight != nil {
		cfg.EphemeralSecretWeight = other.EphemeralSecretWeight
	}
}

func (cfg BootstrapConfig) parametersLiteral() bootstrapping.ParametersLiteral {
	return bootstrapping.ParametersLiteral{
		LogN:                  cfg.LogN,
		LogP:                  cfg.LogP,
		LogSlots:              cfg.LogSlots,
		EphemeralSecretWeight: cfg.EphemeralSecretWeight,
	}
}

func parseRingType(raw string) (ring.Type, error) {
	switch normalizeName(raw) {
	case "", "standard":
		return ring.Standard, nil
	case "conjugateinvariant", "conjugate_invariant", "conjugate-invariant":
		return ring.ConjugateInvariant, nil
	default:
		return ring.Standard, fmt.Errorf("unsupported ring type %q", raw)
	}
}

func normalizeName(v string) string {
	v = strings.TrimSpace(strings.ToLower(v))
	v = strings.ReplaceAll(v, "-", "_")
	return v
}

func copyInts(values []int) []int {
	if len(values) == 0 {
		return nil
	}
	out := make([]int, len(values))
	copy(out, values)
	return out
}

func normalizeOffsets(offsets []int) []int {
	if len(offsets) == 0 {
		return nil
	}
	seen := make(map[int]struct{}, len(offsets))
	out := make([]int, 0, len(offsets))
	for _, offset := range offsets {
		if offset == 0 {
			continue
		}
		if _, ok := seen[offset]; ok {
			continue
		}
		seen[offset] = struct{}{}
		out = append(out, offset)
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func mergeOffsets(sets ...[]int) []int {
	var out []int
	seen := map[int]struct{}{}
	for _, set := range sets {
		for _, v := range set {
			if v == 0 {
				continue
			}
			if _, ok := seen[v]; ok {
				continue
			}
			seen[v] = struct{}{}
			out = append(out, v)
		}
	}
	return out
}

func decodeAnyInto(raw map[string]json.RawMessage, keys []string, dst any) (bool, error) {
	for _, key := range keys {
		value, ok := raw[key]
		if !ok || len(value) == 0 || string(value) == "null" {
			continue
		}
		if err := json.Unmarshal(value, dst); err != nil {
			return true, fmt.Errorf("invalid %q: %w", key, err)
		}
		return true, nil
	}
	return false, nil
}
