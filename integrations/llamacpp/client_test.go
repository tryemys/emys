package llamacpp

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tryemys/emys/v2/pkg/embedding"
)

func testClient(t *testing.T, baseURL string) *Client {
	t.Helper()
	c, err := New(baseURL)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestNewInvalidBaseURL(t *testing.T) {
	for _, base := range []string{
		"", "localhost:8080", "ftp://localhost", "http://", "http://:8080", "http://[]:8080",
		"http://localhost?q=1", "http://localhost#x", "http://localhost/api?", "http://localhost/api#",
	} {
		t.Run(base, func(t *testing.T) {
			c, err := New(base)
			if c != nil || err == nil || !strings.Contains(err.Error(), "HTTP(S) base URL") {
				t.Fatalf("expected invalid URL, got %v, %v", c, err)
			}
		})
	}
}

func TestClientNilContext(t *testing.T) {
	api := testClient(t, "http://example.test")
	var nilCtx context.Context
	if _, err := api.ListModels(nilCtx); !errors.Is(err, embedding.ErrNilContext) {
		t.Fatalf("ListModels: %v", err)
	}
	if _, err := api.Embedding(nilCtx, ModelConfig{}); !errors.Is(err, embedding.ErrNilContext) {
		t.Fatalf("Embedding: %v", err)
	}
}

func checkModel(t *testing.T, got, want embedding.Model) {
	t.Helper()
	if !strings.HasPrefix(got.Revision, "meta:v1:") {
		t.Fatalf("unexpected model revision: %q", got.Revision)
	}
	got.Revision = ""
	if got != want {
		t.Fatalf("got %+v, want %+v", got, want)
	}
}

func TestEmbeddingSingleModel(t *testing.T) {
	alias := "test-encoder-" + strings.Repeat("a", 64)
	tests := []struct {
		name, id string
		cfg      ModelConfig
		wantErr  string
	}{
		{name: "plain", id: "encoder"},
		{name: "literal route", id: alias, cfg: ModelConfig{Model: alias}},
		{name: "no suffix stripping", id: alias, cfg: ModelConfig{Model: "test-encoder"}, wantErr: "not found"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodGet || r.URL.Path != "/api/v1/models" {
					t.Errorf("unexpected request: %s %s", r.Method, r.URL)
				}
				w.Write([]byte(`{"data":[{"id":"` + tt.id + `","meta":{` + testMetadata + `"n_embd":768,"n_ctx":2048}}]}`))
			}))
			defer server.Close()
			api := testClient(t, server.URL+"/api/")
			c, err := api.Embedding(t.Context(), tt.cfg)
			if tt.wantErr != "" {
				if c != nil || err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("expected %q, got %v, %v", tt.wantErr, c, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			checkModel(t, c.Model(), embedding.Model{ID: tt.id, Dimensions: 768, ContextTokens: 2048})
		})
	}
}

func TestOrderingAndIdentity(t *testing.T) {
	const alias = "test-encoder"
	type row struct {
		Index     int       `json:"index"`
		Embedding []float32 `json:"embedding"`
	}
	first, second := make([]float32, 3), make([]float32, 3)
	first[0], second[1] = 1, 1
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{
				{"id": "other", "meta": map[string]int{"n_embd": 768, "n_ctx": 2048}},
				{"id": alias, "meta": json.RawMessage(`{` + testMetadata + `"n_embd":3,"n_ctx":512}`)},
			}})
			return
		}
		var req struct {
			Model string
			Input []string
		}
		if r.URL.Path != "/v1/embeddings" || json.NewDecoder(r.Body).Decode(&req) != nil || len(req.Input) != 2 || req.Model != alias {
			http.Error(w, "unexpected request", 400)
			return
		}
		rows := []row{{1, second}, {0, first}}
		switch req.Input[0] {
		case "duplicate":
			rows[1].Index = 1
		case "switched":
			req.Model += "-other"
		case "missing":
			rows = rows[:1]
		case "negative":
			rows[0].Index = -1
		case "out of range":
			rows[0].Index = len(rows)
		case "wrong width":
			rows[0].Embedding = second[:2]
		case "null component":
			w.Write([]byte(`{"model":"` + alias + `","data":[{"index":0,"embedding":[1,null,0]},{"index":1,"embedding":[0,1,0]}]}`))
			return
		case "missing vector":
			w.Write([]byte(`{"model":"` + alias + `","data":[{"index":0},{"index":1,"embedding":[0,1,0]}]}`))
			return
		case "missing index":
			w.Write([]byte(`{"model":"` + alias + `","data":[{"embedding":[1,0,0]},{"index":1,"embedding":[0,1,0]}]}`))
			return
		}
		json.NewEncoder(w).Encode(map[string]any{"model": req.Model, "data": rows, "usage": nil})
	}))
	defer server.Close()
	api := testClient(t, server.URL)
	cfg := ModelConfig{Model: alias, QueryPrefix: "q: "}
	wrong := cfg
	wrong.Model = "another-encoder"
	if _, err := api.Embedding(t.Context(), wrong); err == nil || !strings.Contains(err.Error(), wrong.Model) {
		t.Fatalf("same dimensions but wrong model: %v", err)
	}
	client, err := api.Embedding(t.Context(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	checkModel(t, client.Model(), embedding.Model{ID: "test-encoder", Dimensions: 3, ContextTokens: 512, QueryPrefix: "q: "})
	got, err := client.Embed(t.Context(), []string{"a", "b"})
	if err != nil || got[0][0] != 1 || got[1][1] != 1 {
		t.Fatalf("misordered vectors: %v", err)
	}
	// Appending to one row must not overwrite the next row in the batch.
	got[1] = append(got[1], 42)
	if got[0][0] != 1 {
		t.Fatal("appending to a vector corrupted another row")
	}
	got[0][0] = 17
	for _, mode := range []string{"duplicate", "switched", "missing", "negative", "out of range", "wrong width", "missing index", "missing vector", "null component"} {
		if _, err := client.Embed(t.Context(), []string{mode, "b"}); !errors.Is(err, embedding.ErrInvalidResult) {
			t.Errorf("%s: %v", mode, err)
		}
	}
	if got[0][0] != 17 {
		t.Fatal("a later request overwrote a returned vector")
	}
}

func TestSharedClientModelIsolation(t *testing.T) {
	const alias = "encoder-a"
	var gets, posts atomic.Int32
	bothStarted := make(chan struct{})
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "GET" && r.URL.Path == "/v1/models" {
			gets.Add(1)
			w.Write([]byte(`{"data":[
				{"id":"` + alias + `","meta":{` + testMetadata + `"n_embd":2,"n_ctx":512}},
				{"id":"encoder-b","meta":{` + testMetadata + `"n_embd":2,"n_ctx":1024}}
			]}`))
			return
		}
		var req struct {
			Model string
			Input []string
		}
		if r.Method != "POST" || r.URL.Path != "/v1/embeddings" || json.NewDecoder(r.Body).Decode(&req) != nil {
			http.Error(w, "unexpected request", 400)
			return
		}
		// Neither batch can complete until both requests are in flight.
		if posts.Add(1) == 2 {
			close(bothStarted)
		}
		select {
		case <-bothStarted:
		case <-r.Context().Done():
			return
		}
		switch {
		case req.Model == alias && slices.Equal(req.Input, []string{"a1", "a2"}):
			w.Write([]byte(`{"model":"` + alias + `","data":[
				{"index":1,"embedding":[2,0]},{"index":0,"embedding":[1,0]}]}`))
		case req.Model == "encoder-b" && slices.Equal(req.Input, []string{"b1", "b2"}):
			w.Write([]byte(`{"model":"encoder-b","data":[
				{"index":1,"embedding":[0,2]},{"index":0,"embedding":[0,1]}]}`))
		case req.Model == alias && slices.Equal(req.Input, []string{"offline"}):
			http.Error(w, "model unavailable", http.StatusServiceUnavailable)
		default:
			t.Errorf("unexpected batch for route %q", req.Model)
			http.Error(w, "unexpected batch", 400)
		}
	}))
	defer server.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	api := testClient(t, server.URL)
	api.httpClient.Transport = server.Client().Transport
	if gets.Load() != 0 || posts.Load() != 0 {
		t.Fatal("New contacted the server")
	}
	ids, err := api.ListModels(ctx)
	if err != nil || !slices.Equal(ids, []string{alias, "encoder-b"}) {
		t.Fatalf("ListModels = %v, %v", ids, err)
	}
	var wg sync.WaitGroup
	var clients [2]embedding.Client
	for i, cfg := range []ModelConfig{{Model: ids[0]}, {Model: ids[1], QueryPrefix: "query: "}} {
		wg.Go(func() {
			client, err := api.Embedding(ctx, cfg)
			if err != nil {
				t.Errorf("bind %s: %v", cfg.Model, err)
				return
			}
			clients[i] = client
		})
	}
	wg.Wait()
	if t.Failed() {
		return
	}
	a, b := clients[0], clients[1]
	if rows, err := a.Embed(ctx, nil); err != nil || rows == nil || len(rows) != 0 || posts.Load() != 0 {
		t.Fatalf("empty batch: rows=%v err=%v posts=%d", rows, err, posts.Load())
	}
	for i, c := range clients {
		wg.Go(func() {
			input := [][]string{{"a1", "a2"}, {"b1", "b2"}}[i]
			rows, err := c.Embed(ctx, input)
			if err != nil || len(rows) != 2 || rows[0][i] != 1 || rows[1][i] != 2 {
				t.Errorf("client %d: incorrect batch or ordering: %v", i, err)
			}
		})
	}
	wg.Wait()
	if _, err := a.Embed(ctx, []string{"offline"}); err == nil || !strings.Contains(err.Error(), "503") {
		t.Fatalf("expected unavailable model, got %v", err)
	}
	checkModel(t, a.Model(), embedding.Model{ID: "encoder-a", Dimensions: 2, ContextTokens: 512})
	checkModel(t, b.Model(), embedding.Model{ID: "encoder-b", Dimensions: 2, ContextTokens: 1024, QueryPrefix: "query: "})
	if a.Model().Revision == b.Model().Revision {
		t.Fatal("different routes have the same revision")
	}
	if gets.Load() != 3 || posts.Load() != 3 {
		t.Fatalf("expected one listing, two discoveries and three batches, got %d GET, %d POST", gets.Load(), posts.Load())
	}
}
