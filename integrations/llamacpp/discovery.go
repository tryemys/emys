package llamacpp

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/tryemys/emys/v2/pkg/embedding"
)

const (
	modelsPath   = "/v1/models"
	statusLoaded = "loaded"
	probeText    = "." // Minimal non-empty input to trigger model loading.
)

type modelMetadata struct {
	VocabType    *int   `json:"vocab_type"`
	VocabSize    int    `json:"n_vocab"`
	TrainContext int    `json:"n_ctx_train"`
	Dimensions   *int   `json:"n_embd"`
	Context      *int   `json:"n_ctx"`
	Params       uint64 `json:"n_params"`
	Size         uint64 `json:"size"`
	FileType     string `json:"ftype"`
}

// ListModels returns exact model IDs in server order, including unloaded models.
// Each call issues one GET /v1/models without following redirects, loading
// models or verifying embedding support.
func (c *Client) ListModels(ctx context.Context) ([]string, error) {
	ids, _, err := c.fetchModels(ctx)
	return ids, err
}

// Decode status and metadata only for the selected ID. Other models may
// have incompatible metadata or be unloaded.
type modelsResponse struct {
	Data []struct {
		ID     string          `json:"id"`
		Status json.RawMessage `json:"status"`
		Meta   json.RawMessage `json:"meta"`
	} `json:"data"`
}

func (c *Client) fetchModels(ctx context.Context) ([]string, *modelsResponse, error) {
	var models modelsResponse
	err := c.request(ctx, modelsPath, nil, func(data []byte) error {
		if err := json.Unmarshal(data, &models); err != nil {
			return fmt.Errorf("invalid JSON response: %w", err)
		}
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	if models.Data == nil {
		return nil, nil, fmt.Errorf("llama.cpp %s: expected data array", modelsPath)
	}
	ids := make([]string, len(models.Data))
	for i, entry := range models.Data {
		if strings.TrimSpace(entry.ID) == "" {
			return nil, nil, fmt.Errorf("llama.cpp %s: empty data[%d].id", modelsPath, i)
		}
		ids[i] = entry.ID
	}
	return ids, &models, nil
}

func (c *Client) lookup(ctx context.Context, name string) (string, *modelMetadata, error) {
	ids, models, err := c.fetchModels(ctx)
	if err != nil {
		return "", nil, err
	}
	i, err := selectModel(ids, name)
	if err != nil {
		return "", nil, err
	}
	selected := models.Data[i]
	if selected.Status != nil {
		var status *struct {
			Value string `json:"value"`
		}
		if err := json.Unmarshal(selected.Status, &status); err != nil {
			return "", nil, fmt.Errorf("llama.cpp: model %q status: %w", selected.ID, err)
		}
		// A non-resident model may report stale or incomplete metadata.
		if status != nil && status.Value != statusLoaded {
			return selected.ID, nil, nil
		}
	}
	if selected.Meta == nil {
		return selected.ID, nil, nil
	}
	var meta modelMetadata
	if err := json.Unmarshal(selected.Meta, &meta); err != nil {
		return "", nil, fmt.Errorf("llama.cpp: model %q meta: %w", selected.ID, err)
	}
	if d := meta.Dimensions; d != nil && *d <= 0 {
		return "", nil, fmt.Errorf("llama.cpp: model %q invalid dimensions n_embd=%d", selected.ID, *d)
	}
	if n := meta.Context; n != nil && *n <= 0 {
		return "", nil, fmt.Errorf("llama.cpp: model %q invalid context_tokens n_ctx=%d", selected.ID, *n)
	}
	return selected.ID, &meta, nil
}

// validateFingerprintMetadata converts the final response to the v1 value.
func (meta modelMetadata) validateFingerprintMetadata(id string) (fingerprintData, error) {
	var invalid []string
	if meta.VocabType == nil || *meta.VocabType < 0 {
		invalid = append(invalid, "vocab_type")
	}
	if meta.VocabSize <= 0 {
		invalid = append(invalid, "n_vocab")
	}
	if meta.TrainContext <= 0 {
		invalid = append(invalid, "n_ctx_train")
	}
	if meta.Dimensions == nil {
		invalid = append(invalid, "n_embd")
	}
	if meta.Params == 0 {
		invalid = append(invalid, "n_params")
	}
	if meta.Size == 0 {
		invalid = append(invalid, "size")
	}
	if strings.TrimSpace(meta.FileType) == "" {
		invalid = append(invalid, "ftype")
	}
	if len(invalid) != 0 {
		return fingerprintData{}, fmt.Errorf("llama.cpp: model %q missing or invalid %s; check llama-server version and %s",
			id, strings.Join(invalid, ", "), modelsPath)
	}
	return fingerprintData{
		ID:           id,
		VocabType:    *meta.VocabType,
		VocabSize:    meta.VocabSize,
		TrainContext: meta.TrainContext,
		Dimensions:   *meta.Dimensions,
		Params:       meta.Params,
		Size:         meta.Size,
		FileType:     meta.FileType,
	}, nil
}

func (c *Client) resolveModel(ctx context.Context, cfg ModelConfig) (embedding.Model, error) {
	id, meta, err := c.lookup(ctx, cfg.Model)
	if err != nil {
		return embedding.Model{}, err
	}
	cfg.Model = id
	if meta == nil || meta.Dimensions == nil || meta.Context == nil {
		meta, err = c.probe(ctx, cfg.Model)
		if err != nil {
			return embedding.Model{}, err
		}
	}
	identity, err := meta.validateFingerprintMetadata(cfg.Model)
	if err != nil {
		return embedding.Model{}, err
	}
	model := embedding.Model{
		ID:             cfg.Model,
		Dimensions:     identity.Dimensions,
		ContextTokens:  *meta.Context,
		DocumentPrefix: cfg.DocumentPrefix,
		QueryPrefix:    cfg.QueryPrefix,
	}
	model.Revision, err = fingerprint(identity)
	if err != nil {
		return embedding.Model{}, err
	}
	return model, nil
}

func (c *Client) probe(ctx context.Context, id string) (*modelMetadata, error) {
	rows, err := c.embed(ctx, id, []string{probeText}, 0)
	if err != nil {
		return nil, fmt.Errorf("llama.cpp: probing %q: %w", id, err)
	}
	width := len(rows[0])
	if width == 0 {
		return nil, fmt.Errorf("%w: empty llama.cpp probe embedding", embedding.ErrInvalidResult)
	}
	_, meta, err := c.lookup(ctx, id)
	if err != nil {
		return nil, fmt.Errorf("llama.cpp: checking model after probe: %w", err)
	}
	if meta == nil || meta.Dimensions == nil {
		return nil, fmt.Errorf("llama.cpp: incomplete runtime metadata for %q after probe: expected loaded model with n_embd", id)
	}
	if meta.Context == nil {
		return nil, fmt.Errorf("llama.cpp: incomplete runtime metadata for %q after probe: expected positive n_ctx", id)
	}
	if width != *meta.Dimensions {
		return nil, fmt.Errorf("%w: llama.cpp probe dimensions %d, metadata %d",
			embedding.ErrInvalidResult, width, *meta.Dimensions)
	}
	return meta, nil
}

func selectModel(ids []string, name string) (int, error) {
	if len(ids) == 0 {
		return -1, fmt.Errorf("llama.cpp: no models available")
	}
	if len(ids) > 1 && strings.TrimSpace(name) == "" {
		return -1, fmt.Errorf("llama.cpp: multiple models available, configure Model")
	}

	selected := -1
	for i, id := range ids {
		if name != "" && name != id {
			continue
		}
		if selected != -1 {
			return -1, fmt.Errorf("llama.cpp: ambiguous model %q", name)
		}
		selected = i
	}
	if selected == -1 {
		return -1, fmt.Errorf("llama.cpp: model %q not found; available: %q", name, ids)
	}
	return selected, nil
}
