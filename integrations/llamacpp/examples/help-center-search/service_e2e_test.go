package main

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"io/fs"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/tryemys/emys/v2/integrations/llamacpp"
	"github.com/tryemys/emys/v2/pkg/chunk"
	"github.com/tryemys/emys/v2/pkg/document"
	"github.com/tryemys/emys/v2/pkg/embedding"
	"github.com/tryemys/emys/v2/pkg/semantic/index"
	"github.com/tryemys/emys/v2/pkg/semantic/service"
)

type embeddingServer struct {
	URL         string
	discoveries atomic.Int32
	mu          sync.Mutex
	inputs      map[string]int
}

func newEmbeddingServer(t *testing.T, id string) *embeddingServer {
	t.Helper()
	s := &embeddingServer{inputs: make(map[string]int)}
	mux := http.NewServeMux()
	models := func(w http.ResponseWriter, r *http.Request) {
		s.discoveries.Add(1)
		meta := map[string]any{
			"n_embd": 2, "n_ctx": 512, "n_ctx_train": 1024, "vocab_type": 2,
			"n_vocab": 256, "n_params": 1024, "size": 2048, "ftype": "F16",
		}
		routes := []map[string]any{{"id": id, "meta": meta}}
		if r.URL.Path != "/direct/v1/models" {
			routes = append(routes, map[string]any{"id": "other", "meta": maps.Clone(meta)})
		}
		switch r.URL.Path {
		case "/updated/v1/models":
			meta["size"] = 4096
		case "/context/v1/models":
			meta["n_ctx"] = 1024
		}
		json.NewEncoder(w).Encode(map[string]any{"data": routes})
	}
	mux.HandleFunc("GET /v1/models", models)
	mux.HandleFunc("GET /{deployment}/v1/models", models)
	embed := func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Model string   `json:"model"`
			Input []string `json:"input"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if request.Model != id {
			t.Errorf("unexpected route %q", request.Model)
		}
		s.mu.Lock()
		for _, input := range request.Input {
			s.inputs[input]++
		}
		s.mu.Unlock()

		// Return rows in reverse order to exercise the adapter's index mapping.
		var rows []map[string]any
		for i := len(request.Input) - 1; i >= 0; i-- {
			vector := []float32{0, 1}
			if strings.Contains(strings.ToLower(request.Input[i]), "hotel") {
				vector = []float32{1, 0}
			}
			rows = append(rows, map[string]any{"index": i, "embedding": vector})
		}
		json.NewEncoder(w).Encode(map[string]any{"model": request.Model, "data": rows})
	}
	mux.HandleFunc("POST /v1/embeddings", embed)
	mux.HandleFunc("POST /direct/v1/embeddings", embed)
	server := httptest.NewServer(mux)
	t.Cleanup(server.Close)
	s.URL = server.URL
	return s
}

func (s *embeddingServer) checkInputs(t *testing.T, want map[string]int) {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	if !maps.Equal(s.inputs, want) {
		t.Fatalf("provider inputs = %v, want %v", s.inputs, want)
	}
}

func testAPI(t *testing.T, baseURL string) *llamacpp.Client {
	t.Helper()
	api, err := llamacpp.New(baseURL)
	if err != nil {
		t.Fatal(err)
	}
	return api
}

func TestDocumentPipelineFromProviderToSearch(t *testing.T) {
	server := newEmbeddingServer(t, "test-model")
	cfg := llamacpp.ModelConfig{
		DocumentPrefix: "search_document: ", QueryPrefix: "search_query: ",
	}
	bind := func(api *llamacpp.Client, cfg llamacpp.ModelConfig) embedding.Client {
		t.Helper()
		c, err := api.Embedding(t.Context(), cfg)
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	direct := bind(testAPI(t, server.URL+"/direct"), cfg)
	path := createHelpIndex(t, direct)
	api := testAPI(t, server.URL)
	cfg.Model = "other"
	other := bind(api, cfg)
	cfg.Model = "test-model"
	router := bind(api, cfg)
	if router.Model() != direct.Model() {
		t.Fatalf("router model %+v differs from direct %+v", router.Model(), direct.Model())
	}
	checkHelpIndex(t, path, router, other)

	updated := bind(testAPI(t, server.URL+"/updated"), cfg)
	wantModel := direct.Model()
	wantModel.Revision = updated.Model().Revision
	if updated.Model() != wantModel || updated.Model().Revision == direct.Model().Revision {
		t.Fatalf("size change should affect only revision: %+v", updated.Model())
	}
	checkRevisionMismatch(t, path, updated)

	longer := bind(testAPI(t, server.URL+"/context"), cfg)
	wantModel = direct.Model()
	wantModel.ContextTokens = 1024
	if longer.Model() != wantModel {
		t.Fatalf("context change affected model identity: %+v", longer.Model())
	}
	checkRejectedIndex(t, path, longer)
	cfg.QueryPrefix = "different: "
	prefixed := bind(api, cfg)
	wantModel = direct.Model()
	wantModel.QueryPrefix = cfg.QueryPrefix
	if prefixed.Model() != wantModel {
		t.Fatalf("prefix change affected model identity: %+v", prefixed.Model())
	}
	checkRejectedIndex(t, path, prefixed)
	if got := server.discoveries.Load(); got != 6 {
		t.Fatalf("got %d discoveries, want one per model binding", got)
	}

	server.checkInputs(t, map[string]int{
		"search_document: A quiet hotel near a river.":        1,
		"search_document: Cargo shipping on European rivers.": 1,
		"search_query: hotel by a river":                      1,
	})

	for _, revision := range []string{"manual-v1", "hf:org/encoder@" + strings.Repeat("a", 40) + "/model.gguf"} {
		t.Run(revision, func(t *testing.T) {
			model := direct.Model()
			model.Revision = revision
			legacy, err := embedding.NewClient(model, direct.Embed)
			if err != nil {
				t.Fatal(err)
			}
			legacyPath := createHelpIndex(t, legacy)
			checkRevisionMismatch(t, legacyPath, router)
		})
	}
}

func TestConfiguredModelPrefixes(t *testing.T) {
	const id = "nomic-embed-text"
	server := newEmbeddingServer(t, id)
	api := testAPI(t, server.URL+"/direct")
	cfg := llamacpp.ModelConfig{
		Model:          id,
		DocumentPrefix: "search_document: ",
		QueryPrefix:    "search_query: ",
	}
	client, err := api.Embedding(t.Context(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	plain, err := api.Embedding(t.Context(), llamacpp.ModelConfig{Model: id})
	if err != nil {
		t.Fatal(err)
	}
	if client.Model().Revision != plain.Model().Revision {
		t.Fatal("configuring prefixes changed the fingerprint")
	}
	config, err := service.DefaultConfig(client.Model())
	if err != nil {
		t.Fatal(err)
	}
	config.Persistence = &service.PersistenceConfig{Path: t.TempDir()}
	svc, err := service.New(t.Context(), client, config)
	if err != nil {
		t.Fatal(err)
	}
	doc := document.Document{ID: "doc", Fields: map[string]document.FieldData{"body": {Text: "hello"}}}
	if err := svc.AddDocument(t.Context(), doc); err != nil {
		t.Fatal(err)
	}
	if err := svc.Commit(t.Context()); err != nil {
		t.Fatal(err)
	}
	checkRejectedIndex(t, config.Persistence.Path, plain)
	if _, err := svc.Search(t.Context(), "hello", service.SearchOptions{MaxResults: 1}); err != nil {
		t.Fatal(err)
	}
	server.checkInputs(t, map[string]int{"search_document: hello": 1, "search_query: hello": 1})
}

func createHelpIndex(t *testing.T, embeddingClient embedding.Client) string {
	t.Helper()
	config, err := service.DefaultConfig(embeddingClient.Model())
	if err != nil {
		t.Fatal(err)
	}
	config.Persistence = &service.PersistenceConfig{Path: t.TempDir()}
	config.Pipeline.Chunking = chunk.Config{
		TargetBytes: 64, MaxBytes: 96, OverlapBytes: 8,
	}
	svc, err := service.New(t.Context(), embeddingClient, config)
	if err != nil {
		t.Fatal(err)
	}

	docs := []document.Document{
		{ID: "hotel", Fields: map[string]document.FieldData{"body": {Text: "A quiet hotel near a river."}}},
		{ID: "shipping", Fields: map[string]document.FieldData{"body": {Text: "Cargo shipping on European rivers."}}},
	}
	if err := svc.AddDocuments(t.Context(), docs, 32); err != nil {
		t.Fatal(err)
	}
	if err := svc.Commit(t.Context()); err != nil {
		t.Fatal(err)
	}
	return config.Persistence.Path
}

func indexFiles(t *testing.T, path string) map[string][sha256.Size]byte {
	t.Helper()
	files := make(map[string][sha256.Size]byte)
	root := os.DirFS(path)
	err := fs.WalkDir(root, ".", func(name string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() {
			return err
		}
		data, err := fs.ReadFile(root, name)
		if err != nil {
			return err
		}
		files[name] = sha256.Sum256(data)
		return nil
	})
	if err != nil || len(files) == 0 {
		t.Fatalf("reading persisted index: %v, files: %d", err, len(files))
	}
	return files
}

func checkRevisionMismatch(t *testing.T, path string, client embedding.Client) {
	t.Helper()
	before := indexFiles(t, path)
	err := checkRejectedIndex(t, path, client)
	if !strings.Contains(err.Error(), "revision") {
		t.Fatalf("expected revision mismatch, got %v", err)
	}
	if !maps.Equal(before, indexFiles(t, path)) {
		t.Fatal("opening with an incompatible revision modified the persisted index")
	}
}

func checkRejectedIndex(t *testing.T, path string, other embedding.Client) error {
	t.Helper()
	opts := service.OpenOptions{Path: path}
	wrong, err := service.Open(t.Context(), other, opts)
	if wrong != nil || !errors.Is(err, service.ErrModelServiceUnavailable) || !errors.Is(err, index.ErrImmutableConfigMismatch) {
		t.Fatalf("expected incompatible model rejection, got %v, %v", wrong, err)
	}
	return err
}

func checkHelpIndex(t *testing.T, path string, original, other embedding.Client) {
	t.Helper()
	checkRejectedIndex(t, path, other)
	svc, err := service.Open(t.Context(), original, service.OpenOptions{Path: path})
	if err != nil {
		t.Fatal(err)
	}
	result, err := svc.Search(t.Context(), "hotel by a river", service.SearchOptions{MaxResults: 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Hits) != 1 || result.Hits[0].BestChunk.DocID != "hotel" {
		t.Fatalf("search hits = %+v, want hotel", result.Hits)
	}
}
