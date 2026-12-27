package llamacpp

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
)

const fingerprintPrefix = "meta:v1:"

// Field order, names and JSON encoding are part of the persisted v1 contract.
// Changes require a new version and an explicit index migration.
type fingerprintData struct {
	ID           string `json:"id"`
	VocabType    int    `json:"vocab_type"`
	VocabSize    int    `json:"n_vocab"`
	TrainContext int    `json:"n_ctx_train"`
	Dimensions   int    `json:"n_embd"`
	Params       uint64 `json:"n_params"`
	Size         uint64 `json:"size"`
	FileType     string `json:"ftype"`
}

// fingerprint uses only the final, validated metadata for the selected model.
func fingerprint(info fingerprintData) (string, error) {
	data, err := json.Marshal(info)
	if err != nil {
		return "", fmt.Errorf("llama.cpp: encoding fingerprint for %q: %w", info.ID, err)
	}
	return fmt.Sprintf("%s%x", fingerprintPrefix, sha256.Sum256(data)), nil
}
