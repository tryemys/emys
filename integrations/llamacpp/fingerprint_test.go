package llamacpp

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

const fingerprintResponse = `{"data":[{"id":"bge-m3","meta":{"vocab_type":2,"n_vocab":250002,"n_ctx_train":8192,"n_ctx":4096,"n_embd":1024,"n_params":567000000,"size":1134000000,"ftype":"F16"}}]}`
const referenceRevision = "meta:v1:8f7242b49a039a69c9be46c5a0ccb8506f06767e6e1e0e885c9e9154b3e9a298"

func revisionFromResponse(t *testing.T, response string) string {
	t.Helper()
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Method != http.MethodGet || r.URL.RequestURI() != "/v1/models" {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL)
			http.NotFound(w, r)
			return
		}
		io.WriteString(w, response)
	}))
	defer server.Close()

	api := testClient(t, server.URL)
	client, err := api.Embedding(t.Context(), ModelConfig{})
	if err != nil {
		t.Fatal(err)
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("got %d requests, want one", got)
	}
	return client.Model().Revision
}

func TestEmbeddingFingerprintV1(t *testing.T) {
	if got := revisionFromResponse(t, fingerprintResponse); got != referenceRevision {
		t.Fatalf("revision = %q, want %q", got, referenceRevision)
	}
}

func TestFingerprintFields(t *testing.T) {
	for _, tt := range []struct{ field, from, to string }{
		{"id", `"bge-m3"`, `"org/bge-m3:F16"`},
		{"vocab_type", `"vocab_type":2`, `"vocab_type":0`},
		{"n_vocab", `250002`, `250003`},
		{"n_ctx_train", `8192`, `8193`},
		{"n_embd", `1024`, `768`},
		{"n_params", `567000000`, `567000001`},
		{"size", `1134000000`, `1134000001`},
		{"ftype", `"F16"`, `"Q8_0"`},
	} {
		t.Run(tt.field, func(t *testing.T) {
			response := strings.Replace(fingerprintResponse, tt.from, tt.to, 1)
			if revisionFromResponse(t, response) == referenceRevision {
				t.Fatalf("changing %s did not change revision", tt.field)
			}
		})
	}
}

func TestFingerprintIgnoresDeployment(t *testing.T) {
	for _, tt := range []struct{ name, extra string }{
		{"local", `"created":1,"model_path":"/models/bge.gguf"`},
		{"HF", `"created":2,"model_path":"/cache/models--org--bge/snapshots/abc/model.gguf"`},
		{"router", `"status":{"value":"loaded"},"aliases":["other"],"tags":["test"]`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			response := `{"data":[{` + tt.extra + `,"meta":{"ftype":"F16","n_embd":1024,"n_ctx":512,
				"size":1134000000,"n_params":567000000,"n_ctx_train":8192,"n_vocab":250002,
				"vocab_type":2,"extra":true},"id":"bge-m3"}]}`
			if got := revisionFromResponse(t, response); got != referenceRevision {
				t.Fatalf("revision = %q, want %q", got, referenceRevision)
			}
		})
	}
}

func TestFingerprintUint64Precision(t *testing.T) {
	for _, tt := range []struct{ field, value string }{
		{"n_params", "567000000"},
		{"size", "1134000000"},
	} {
		t.Run(tt.field, func(t *testing.T) {
			const high = `18446744073709551615`
			const low = `18446744073709551614`
			a := revisionFromResponse(t, strings.Replace(fingerprintResponse, tt.value, high, 1))
			b := revisionFromResponse(t, strings.Replace(fingerprintResponse, tt.value, low, 1))
			if a == b {
				t.Fatalf("lost precision for %s", tt.field)
			}
		})
	}
}
