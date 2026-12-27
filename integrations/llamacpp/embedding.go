package llamacpp

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"

	"github.com/tryemys/emys/v2/pkg/embedding"
)

// ModelConfig selects an exact model ID from Client.ListModels. Model is
// optional for a single model. The semantic pipeline applies prefixes once,
// preserving trailing spaces. Raw Embed calls send inputs unchanged.
type ModelConfig struct {
	Model          string
	DocumentPrefix string
	QueryPrefix    string
}

// Embedding binds an independent embedding client to one model. It derives
// dimensions, slot context and revision from /v1/models on each binding.
// Both n_embd and n_ctx must be positive. Missing runtime metadata triggers
// one probe, which may load the selected model and evict another model.
// The revision fingerprints metadata, not weight contents.
func (c *Client) Embedding(ctx context.Context, cfg ModelConfig) (embedding.Client, error) {
	model, err := c.resolveModel(ctx, cfg)
	if err != nil {
		return nil, err
	}
	return embedding.NewClient(model, func(ctx context.Context, texts []string) ([][]float32, error) {
		return c.embed(ctx, model.ID, texts, model.Dimensions)
	})
}

type embeddingRequest struct {
	Model  string   `json:"model"`
	Input  []string `json:"input"`
	Format string   `json:"encoding_format"`
}

type embeddingRow struct {
	Index     *int      `json:"index"`
	Embedding []float32 `json:"embedding"`
}

type embeddingResponse struct {
	Model string         `json:"model"`
	Data  []embeddingRow `json:"data"`
}

func preallocateRows(count, dimensions int) []embeddingRow {
	// Dimensions come from the server and are unknown during a probe.
	// Bound the allocation before multiplying the two sizes.
	const maxValues = maxResponseBytes / 4
	const rowOverhead = 8 // An index pointer and a slice header, in float32 units.
	if count <= 0 || dimensions <= 0 || dimensions > maxValues/count-rowOverhead {
		return nil
	}
	values := make([]float32, count*dimensions)
	rows := make([]embeddingRow, count)
	for i := range rows {
		rows[i].Embedding = values[:0:dimensions]
		values = values[dimensions:]
	}
	// Keep lengths zero so missing fields cannot pass validation.
	return rows[:0]
}

func (r *embeddingResponse) decode(data []byte) error {
	if err := json.Unmarshal(data, r); err != nil {
		return fmt.Errorf("invalid JSON response: %w", err)
	}
	// encoding/json silently turns null into zero in a fresh float32 slice.
	// Only inspect the raw vectors when null might be present in the response.
	if !bytes.Contains(data, []byte("null")) {
		return nil
	}
	var raw struct {
		Data []struct {
			Embedding json.RawMessage `json:"embedding"`
		} `json:"data"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return fmt.Errorf("invalid JSON response: %w", err)
	}
	for i, row := range raw.Data {
		if bytes.Contains(row.Embedding, []byte("null")) {
			return fmt.Errorf("%w: null in llama.cpp embedding at row %d", embedding.ErrInvalidResult, i)
		}
	}
	return nil
}

func (c *Client) embed(ctx context.Context, id string, texts []string, dimensions int) ([][]float32, error) {
	if len(texts) == 0 {
		return [][]float32{}, nil
	}
	body, err := json.Marshal(embeddingRequest{Model: id, Input: texts, Format: "float"})
	if err != nil {
		return nil, err
	}
	response := embeddingResponse{Data: preallocateRows(len(texts), dimensions)}
	if err := c.request(ctx, "/v1/embeddings", body, response.decode); err != nil {
		return nil, err
	}
	if response.Model != id || len(response.Data) != len(texts) {
		return nil, fmt.Errorf("%w: llama.cpp returned model %q and %d rows for %d texts", embedding.ErrInvalidResult, response.Model, len(response.Data), len(texts))
	}
	rows := make([][]float32, len(texts))
	for _, row := range response.Data {
		i := row.Index
		if i == nil || *i < 0 || *i >= len(rows) || rows[*i] != nil || row.Embedding == nil {
			return nil, fmt.Errorf("%w: invalid or duplicate llama.cpp row", embedding.ErrInvalidResult)
		}
		rows[*i] = row.Embedding
	}
	return rows, nil
}
