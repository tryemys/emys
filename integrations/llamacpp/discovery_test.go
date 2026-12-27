package llamacpp

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tryemys/emys/v2/pkg/embedding"
)

// Synthetic fields shared by the protocol fixtures, not a particular GGUF.
const testMetadata = `"vocab_type":2,"n_vocab":250002,"n_ctx_train":8192,"n_params":567000000,"size":1134000000,"ftype":"F16",`

func TestListModels(t *testing.T) {
	tests := []struct {
		name, body string
		status     int
		want       []string
		wantErr    string
	}{
		{name: "one", body: `{"data":[{"id":"encoder"}]}`, want: []string{"encoder"}},
		{name: "exact IDs", body: `{"data":[{"id":"org/name:F16","status":{"value":"unloaded"}},{"id":"chat","aliases":["other"],"meta":{"n_embd":false}}]}`, want: []string{"org/name:F16", "chat"}},
		{name: "empty", body: `{"data":[]}`, want: []string{}},
		{name: "missing data", body: `{}`, wantErr: "data"},
		{name: "null", body: `{"data":null}`, wantErr: "data"},
		{name: "blank id", body: `{"data":[{"id":"a"},{"id":" "}]}`, wantErr: "data[1].id"},
		{name: "missing id", body: `{"data":[{}]}`, wantErr: "data[0].id"},
		{name: "bad type", body: `{"data":[{"id":42}]}`, wantErr: "invalid JSON"},
		{name: "truncated", body: `{"data":[`, wantErr: "invalid JSON"},
		{name: "server error", status: 500, wantErr: "500"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if r.Method != "GET" || r.URL.RequestURI() != "/v1/models" {
					t.Errorf("unexpected request: %s %s", r.Method, r.URL)
				}
				if tt.status != 0 {
					w.WriteHeader(tt.status)
				}
				io.WriteString(w, tt.body)
			}))
			defer server.Close()
			api := testClient(t, server.URL)
			api.httpClient.Transport = server.Client().Transport
			got, err := api.ListModels(t.Context())
			if calls.Load() != 1 {
				t.Fatalf("got %d requests, want one", calls.Load())
			}
			if tt.wantErr != "" {
				if got != nil || err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("got %v, %v; want error containing %q", got, err, tt.wantErr)
				}
				return
			}
			if err != nil || got == nil || !slices.Equal(got, tt.want) {
				t.Fatalf("got %v, %v; want %v", got, err, tt.want)
			}
		})
	}
}

func TestListModelsRejectsRedirect(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.URL.Path == "/v1/models" {
			http.Redirect(w, r, "/other", http.StatusFound)
			return
		}
		io.WriteString(w, `{"data":[{"id":"other"}]}`)
	}))
	defer server.Close()
	api := testClient(t, server.URL)
	ids, err := api.ListModels(t.Context())
	if ids != nil || err == nil || !strings.Contains(err.Error(), "302") || calls.Load() != 1 {
		t.Fatalf("got %v, %v after %d requests", ids, err, calls.Load())
	}
}

func TestListModelsRefreshAndCancellation(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			io.WriteString(w, `{"data":[{"id":"old"}]}`)
			return
		}
		io.WriteString(w, `{"data":[{"id":"new"}]}`)
	}))
	defer server.Close()
	api := testClient(t, server.URL)
	for _, id := range []string{"old", "new"} {
		got, err := api.ListModels(t.Context())
		if err != nil || !slices.Equal(got, []string{id}) {
			t.Fatalf("got %v, %v; want %q", got, err, id)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := api.ListModels(ctx); !errors.Is(err, context.Canceled) || calls.Load() != 2 {
		t.Fatalf("got %v after %d requests", err, calls.Load())
	}
}

func TestEmbeddingInvalidMetadata(t *testing.T) {
	const valid = `{` + testMetadata + `"n_embd":2,"n_ctx":512}`
	for _, tt := range []struct {
		name, original, replacement, field string
	}{
		{"missing zero-valued field", `"vocab_type":2,`, "", "vocab_type"},
		{"negative type", `"vocab_type":2`, `"vocab_type":-1`, "vocab_type"},
		{"null vocab", `250002`, `null`, "n_vocab"},
		{"zero training context", `8192`, `0`, "n_ctx_train"},
		{"negative runtime context", `512`, `-1`, "n_ctx"},
		{"fractional width", `"n_embd":2`, `"n_embd":2.5`, "n_embd"},
		{"negative params", `567000000`, `-1`, "n_params"},
		{"zero params", `567000000`, `0`, "n_params"},
		{"overflow", `1134000000`, `18446744073709551616`, "size"},
		{"zero size", `1134000000`, `0`, "size"},
		{"missing format", `"ftype":"F16",`, "", "ftype"},
		{"numeric format", `"F16"`, `1`, "ftype"},
		{"blank format", `"F16"`, `" "`, "ftype"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			meta := strings.Replace(valid, tt.original, tt.replacement, 1)
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if r.Method != "GET" || r.URL.Path != "/v1/models" {
					t.Errorf("unexpected request: %s %s", r.Method, r.URL)
				}
				io.WriteString(w, `{"data":[{"id":"my-route","meta":`+meta+`}]}`)
			}))
			defer server.Close()
			api := testClient(t, server.URL)
			c, err := api.Embedding(t.Context(), ModelConfig{})
			if c != nil || err == nil || !strings.Contains(err.Error(), "my-route") ||
				!strings.Contains(err.Error(), tt.field) || calls.Load() != 1 {
				t.Fatalf("got %v, %v after %d requests; want my-route and %s", c, err, calls.Load(), tt.field)
			}
		})
	}
}

func TestLookupExactMetadata(t *testing.T) {
	const response = `{"data":[{"id":"org/name:F16","meta":{"vocab_type":0,"n_vocab":1,"n_ctx_train":8192,
		"n_embd":2,"n_params":9007199254740993,"size":18446744073709551615,"ftype":" F16 "}}]}`
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, response)
	}))
	defer server.Close()
	c := testClient(t, server.URL)
	id, meta, err := c.lookup(t.Context(), "")
	if err != nil {
		t.Fatal(err)
	}
	m, err := meta.validateFingerprintMetadata(id)
	if err != nil {
		t.Fatal(err)
	}
	if m.ID != "org/name:F16" || m.VocabType != 0 || meta.Context != nil || m.TrainContext != 8192 ||
		m.Params != 9007199254740993 || m.Size != 18446744073709551615 || m.FileType != " F16 " {
		t.Fatalf("metadata changed: %+v", m)
	}
}

func routerFixture(t *testing.T, name string) string {
	t.Helper()
	data, err := os.ReadFile("testdata/router/" + name + ".json")
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func TestEmbeddingResolvesModel(t *testing.T) {
	cold := routerFixture(t, "cold")
	warm := strings.Replace(routerFixture(t, "after-bge"), `"n_ctx_train": 8192,`, testMetadata, 1)
	evicted := routerFixture(t, "after-nomic")
	replaceID := func(body string) string { return strings.ReplaceAll(body, "bge-m3", "other") }
	probe := `{"model":"bge-m3","data":[{"index":0,"embedding":[1` + strings.Repeat(",0", 1023) + `]}]}`
	missingContext := `{"data":[{"id":"bge-m3","meta":{` + testMetadata + `"n_embd":1024}}]}`
	direct := `{"data":[{"id":"bge-m3","meta":{` + testMetadata + `"n_embd":1024,"n_ctx":4096}}]}`
	zeroContext := strings.Replace(direct, `"n_ctx":4096`, `"n_ctx":0`, 1)
	tests := []struct {
		name              string
		first, post, last string
		postStatus        int
		wantContext       int
		autoSelect        bool
		wantErr           string
	}{
		{name: "warm", first: warm, wantContext: 2048},
		{name: "bad neighbor", first: strings.Replace(warm, `"id": "nomic-embed-text"`, `"id":"nomic","meta":{"size":false}`, 1), wantContext: 2048},
		{name: "incomplete final metadata", first: cold, post: probe, last: routerFixture(t, "after-bge"), wantErr: "ftype"},
		{name: "no merge", first: strings.Replace(warm, `"loaded"`, `"unloaded"`, 1), post: probe, last: strings.Replace(warm, `"ftype":"F16",`, "", 1), wantErr: "ftype"},
		{name: "direct ready", first: direct, wantContext: 4096},
		{name: "direct missing context", first: missingContext, post: probe, last: direct, wantContext: 4096},
		{name: "direct still missing context", first: missingContext, post: probe, last: missingContext, wantErr: "n_ctx"},
		{name: "direct zero context", first: zeroContext, wantErr: "n_ctx"},
		{name: "zero context after probe", first: cold, post: probe, last: zeroContext, wantErr: "n_ctx"},
		{name: "direct after probe", first: `{"data":[{"id":"bge-m3"}]}`, post: probe, last: direct, wantContext: 4096},
		{name: "auto-selected model replaced during probe", autoSelect: true,
			first: missingContext, post: probe, last: replaceID(direct), wantErr: "not found"},
		{name: "cold", first: cold, post: probe, last: warm, wantContext: 2048},
		{name: "ignore stale cold metadata",
			first: `{"data":[{"id":"bge-m3","status":{"value":"unloaded"},"meta":{"n_embd":"unknown"}}]}`,
			post:  probe, last: warm, wantContext: 2048},
		{name: "null in probe", first: cold, post: strings.Replace(probe, "[1,", "[null,", 1), wantErr: "null"},
		{name: "evicted", first: evicted, post: probe, last: warm, wantContext: 2048},
		{name: "partial", first: strings.Replace(warm, `"n_ctx": 2048,`, "", 1),
			post: probe, last: warm, wantContext: 2048},
		{name: "zero width", first: strings.Replace(warm, "1024", "0", 1), wantErr: "invalid dimensions"},
		{name: "zero slot", first: strings.Replace(warm, `"n_ctx": 2048`, `"n_ctx": 0`, 1), wantErr: "context_tokens"},
		{name: "still cold", first: cold, post: probe, last: evicted, wantErr: "incomplete runtime"},
		{name: "missing slot", first: cold, post: probe, last: missingContext, wantErr: "incomplete runtime"},
		{name: "changed route", first: cold, post: probe, last: replaceID(warm), wantErr: "not found"},
		{name: "disappeared", first: cold, post: probe, last: `{"data":[]}`, wantErr: "no models"},
		{name: "wrong width", first: cold, post: probe, last: strings.Replace(warm, "1024", "768", 1),
			wantErr: "probe dimensions"},
		{name: "wrong response model", first: cold, post: replaceID(probe), wantErr: "returned model"},
		{name: "empty vector", first: cold, post: `{"model":"bge-m3","data":[{"index":0,"embedding":[]}]}`,
			wantErr: "empty"},
		{name: "bad format", first: cold, post: `{"data":false}`, wantErr: "invalid JSON response"},
		{name: "access denied", first: cold, post: "denied", postStatus: 403, wantErr: "403 Forbidden"},
		{name: "manual warmup", first: cold, post: routerFixture(t, "autoload-disabled"),
			postStatus: 400, wantErr: "warm it up"},
		{name: "bad weights", first: cold, post: routerFixture(t, "load-failed"),
			postStatus: 500, wantErr: "failed to load"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				step := calls.Add(1)
				switch {
				case step == 1 && r.Method == "GET" && r.URL.RequestURI() == "/v1/models":
					w.Write([]byte(tt.first))
				case step == 2 && tt.post != "" && r.Method == "POST" && r.URL.RequestURI() == "/v1/embeddings":
					var body struct {
						Model  string
						Input  []string
						Format string `json:"encoding_format"`
					}
					if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
						t.Error(err)
					}
					if body.Model != "bge-m3" || body.Format != "float" || !slices.Equal(body.Input, []string{"."}) {
						t.Errorf("unexpected probe: %+v", body)
					}
					if tt.postStatus != 0 {
						w.WriteHeader(tt.postStatus)
					}
					w.Write([]byte(tt.post))
				case step == 3 && tt.last != "" && r.Method == "GET" && r.URL.RequestURI() == "/v1/models":
					w.Write([]byte(tt.last))
				default:
					t.Errorf("unexpected request %d: %s %s", step, r.Method, r.URL)
					w.WriteHeader(http.StatusBadRequest)
				}
			}))
			defer server.Close()
			api := testClient(t, server.URL)
			api.httpClient.Transport = server.Client().Transport
			cfg := ModelConfig{
				Model:       "bge-m3",
				QueryPrefix: "query: ", DocumentPrefix: "doc: ",
			}
			if tt.autoSelect {
				cfg.Model = ""
			}
			c, err := api.Embedding(t.Context(), cfg)
			wantCalls := int32(1)
			if tt.post != "" {
				wantCalls++
			}
			if tt.last != "" {
				wantCalls++
			}
			if calls.Load() != wantCalls {
				t.Fatalf("got %d requests, want %d", calls.Load(), wantCalls)
			}
			if tt.wantErr != "" {
				if c != nil || err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("want %q and nil client, got %v, %v", tt.wantErr, c, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			want := embedding.Model{
				ID: "bge-m3", Dimensions: 1024, ContextTokens: tt.wantContext,
				DocumentPrefix: cfg.DocumentPrefix, QueryPrefix: cfg.QueryPrefix,
			}
			checkModel(t, c.Model(), want)
		})
	}
}

type stalledTransport struct {
	calls int
}

func (s *stalledTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	s.calls++
	<-r.Context().Done()
	return nil, r.Context().Err()
}

func TestEmbeddingDiscoveryTimeout(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		transport := &stalledTransport{}
		api := testClient(t, "http://example.test")
		api.httpClient.Transport = transport
		start := time.Now()
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		c, err := api.Embedding(ctx, ModelConfig{})
		if c != nil || !errors.Is(err, context.DeadlineExceeded) || transport.calls != 1 {
			t.Fatalf("got %v, %v after %d requests", c, err, transport.calls)
		}
		if elapsed := time.Since(start); elapsed != time.Second {
			t.Fatalf("discovery took %v, want %v", elapsed, time.Second)
		}
	})
}

func TestEmbeddingCanceledProbe(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	cold := routerFixture(t, "cold")
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch calls.Add(1) {
		case 1:
			w.Write([]byte(cold))
		case 2:
			io.Copy(io.Discard, r.Body)
			cancel()
			select {
			case <-r.Context().Done():
			case <-time.After(3 * time.Second):
				t.Error("probe request was not canceled")
			}
		default:
			t.Errorf("unexpected request after cancellation: %s", r.URL)
		}
	}))
	defer server.Close()
	api := testClient(t, server.URL)
	c, err := api.Embedding(ctx, ModelConfig{Model: "bge-m3"})
	if c != nil || !errors.Is(err, context.Canceled) || calls.Load() != 2 {
		t.Fatalf("got %v, %v after %d requests", c, err, calls.Load())
	}
}

func TestSelectModel(t *testing.T) {
	const a = "bge-m3"
	tests := []struct {
		name    string
		ids     []string
		model   string
		wantID  string
		wantErr string
	}{
		{name: "empty list", wantErr: "no models"},
		{name: "single default", ids: []string{a}, wantID: a},
		{name: "missing name", ids: []string{a, "nomic"}, wantErr: "configure Model"},
		{name: "exact name only", ids: []string{a, "nomic"}, model: "bge", wantErr: `available: ["bge-m3" "nomic"]`},
		{name: "single mismatch", ids: []string{"nomic"}, model: "other", wantErr: `available: ["nomic"]`},
		{name: "first", ids: []string{a, "nomic"}, model: "bge-m3", wantID: a},
		{name: "last", ids: []string{"nomic", a}, model: "bge-m3", wantID: a},
		{name: "duplicate", ids: []string{a, a}, model: a, wantErr: "ambiguous"},
		{name: "similar routes", ids: []string{a + "-v2", a}, model: a, wantID: a},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := selectModel(tt.ids, tt.model)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("got %v, want error containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if tt.ids[got] != tt.wantID {
				t.Fatalf("unexpected selection: %+v", got)
			}
		})
	}
}
