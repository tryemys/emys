//go:build integration

package llamacpp

import (
	"math"
	"os"
	"testing"
)

// See "Router integration tests" in the adapter README for the required routes.
func TestRouterRoundTrip(t *testing.T) {
	base := os.Getenv("LLAMA_ROUTER_URL")
	if base == "" {
		t.Skip("set LLAMA_ROUTER_URL to a dedicated test router")
	}
	api := testClient(t, base)
	ctx := t.Context()
	a, err := api.Embedding(ctx, ModelConfig{Model: "bge-m3"})
	if err != nil {
		t.Fatal(err)
	}
	input := []string{"winter", "hot springs"}
	first, err := a.Embed(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	b, err := api.Embedding(ctx, ModelConfig{
		Model:          "nomic-embed-text",
		DocumentPrefix: "search_document: ", QueryPrefix: "search_query: ",
	})
	if err != nil {
		t.Fatal(err)
	}
	if m := a.Model(); m.Dimensions != 1024 || m.ContextTokens != 2048 {
		t.Fatalf("unexpected BGE metadata: %+v", m)
	}
	if m := b.Model(); m.Dimensions != 768 || m.ContextTokens != 2048 {
		t.Fatalf("unexpected Nomic metadata: %+v", m)
	}
	if _, err := b.Embed(ctx, []string{b.Model().QueryPrefix + input[0], b.Model().DocumentPrefix + input[1]}); err != nil {
		t.Fatal(err)
	}
	again, err := a.Embed(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	for i, row := range first {
		var dot, xx, yy float64
		for j, v := range row {
			x, y := float64(v), float64(again[i][j])
			dot += x * y
			xx += x * x
			yy += y * y
		}
		cosine := dot / math.Sqrt(xx*yy)
		if math.IsNaN(cosine) || cosine < 0.9999 {
			t.Errorf("BGE row %d changed after switching models: cosine %g", i, cosine)
		}
		t.Logf("BGE row %d cosine %.8f", i, cosine)
	}
}
