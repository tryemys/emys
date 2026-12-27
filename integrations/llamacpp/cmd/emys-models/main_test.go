package main

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestRun(t *testing.T) {
	for _, tt := range []struct {
		name, body string
		status     int
		code       int
		out, diag  string
	}{
		{
			name: "exact IDs including cold route", status: http.StatusOK,
			body: `{"data":[{"id":"org/name:Q8_0","status":{"value":"unloaded"}},{"id":"bge-m3"}]}`,
			out:  "org/name:Q8_0\nbge-m3\n",
		},
		{name: "empty", status: http.StatusOK, body: `{"data":[]}`, diag: "no models"},
		{name: "server error", status: http.StatusBadGateway, code: 1, diag: "502"},
		{name: "malformed response", status: http.StatusOK, body: `{`, code: 1, diag: "invalid JSON"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if r.Method != http.MethodGet || r.URL.RequestURI() != "/api/v1/models" {
					t.Errorf("unexpected request: %s %s", r.Method, r.URL)
				}
				w.WriteHeader(tt.status)
				w.Write([]byte(tt.body))
			}))
			defer server.Close()

			var out, diag bytes.Buffer
			code := run(t.Context(), []string{"-llama-url", server.URL + "/api"}, &out, &diag)
			if calls.Load() != 1 {
				t.Fatalf("got %d requests, want one", calls.Load())
			}
			if code != tt.code || out.String() != tt.out || !strings.Contains(diag.String(), tt.diag) ||
				(tt.diag == "" && diag.Len() != 0) {
				t.Fatalf("exit %d, stdout %q, stderr %q", code, out.String(), diag.String())
			}
		})
	}
}

func TestRunCanceled(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cancel()
		<-r.Context().Done()
	}))
	defer server.Close()
	var out, diag bytes.Buffer
	code := run(ctx, []string{"-llama-url", server.URL}, &out, &diag)
	if code != 130 || out.Len() != 0 || !strings.Contains(diag.String(), "canceled") {
		t.Fatalf("exit %d, stdout %q, stderr %q", code, out.String(), diag.String())
	}
}

func TestRunArguments(t *testing.T) {
	t.Run("missing URL", func(t *testing.T) {
		var out, diag bytes.Buffer
		code := run(t.Context(), nil, &out, &diag)
		if code != 2 || out.Len() != 0 || !strings.Contains(diag.String(), "-llama-url") {
			t.Fatalf("exit %d, stdout %q, stderr %q", code, out.String(), diag.String())
		}
	})

	for _, tt := range []struct {
		arg  string
		code int
	}{
		{"-help", 0},
		{"-model", 2},
		{"unexpected", 2},
	} {
		t.Run(tt.arg, func(t *testing.T) {
			var out, diag bytes.Buffer
			code := run(t.Context(), []string{tt.arg}, &out, &diag)
			if code != tt.code || out.Len() != 0 || diag.Len() == 0 {
				t.Fatalf("exit %d, stdout %q, stderr %q", code, out.String(), diag.String())
			}
		})
	}
}
