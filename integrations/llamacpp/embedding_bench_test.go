package llamacpp

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
)

// BenchmarkEmbed includes loopback HTTP and the mock handler, but no inference.
func BenchmarkEmbed(b *testing.B) {
	b.Run("length", func(b *testing.B) { benchmarkEmbed(b, false) })
	b.Run("chunked", func(b *testing.B) { benchmarkEmbed(b, true) })
}

func benchmarkEmbed(b *testing.B, chunked bool) {
	const dimensions = 1024
	for _, batch := range []int{1, 8, 64} {
		b.Run(fmt.Sprintf("batch=%d", batch), func(b *testing.B) {
			texts := make([]string, batch)
			rows := make([]map[string]any, batch)
			for i := range texts {
				texts[i] = strings.Repeat("sample text ", 64)
				vector := make([]float32, dimensions)
				for j := range vector {
					vector[j] = float32((j*37+i)%1024-512) / 10000
				}
				rows[i] = map[string]any{"index": i, "embedding": vector}
			}
			const id = "test-encoder"
			body, err := json.Marshal(map[string]any{"model": id, "data": rows})
			if err != nil {
				b.Fatal(err)
			}
			length := strconv.Itoa(len(body))
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if _, err := io.Copy(io.Discard, r.Body); err != nil {
					b.Error(err)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				if chunked {
					w.(http.Flusher).Flush()
				} else {
					w.Header().Set("Content-Length", length)
				}
				if _, err := w.Write(body); err != nil {
					b.Error(err)
				}
			}))
			defer server.Close()
			client, err := New(server.URL)
			if err != nil {
				b.Fatal(err)
			}
			ctx := b.Context()
			if vectors, err := client.embed(ctx, id, texts, dimensions); err != nil || len(vectors[0]) != dimensions {
				b.Fatalf("warmup: expected %d dimensions, err=%v", dimensions, err)
			}
			b.ReportAllocs()
			b.SetBytes(int64(len(body)))
			for b.Loop() {
				if _, err := client.embed(ctx, id, texts, dimensions); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
