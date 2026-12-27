// Package llamacpp connects the semantic engine to a direct or routed llama-server.
// Create one Client per server and reuse it to list and bind models.
package llamacpp

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"

	"github.com/tryemys/emys/v2/pkg/embedding"
)

// Client provides concurrent access to one llama-server. Create it with New.
type Client struct {
	baseURL    string
	httpClient http.Client
}

// New requires an HTTP(S) base URL and makes no network requests.
// Requests do not follow redirects. Use context deadlines to set timeouts.
func New(baseURL string) (*Client, error) {
	u, err := url.Parse(baseURL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") ||
		u.Hostname() == "" || strings.ContainsAny(baseURL, "?#") {
		return nil, fmt.Errorf("llama.cpp: expected HTTP(S) base URL")
	}
	return &Client{
		baseURL: strings.TrimRight(baseURL, "/"),
		httpClient: http.Client{
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
	}, nil
}

func (c *Client) request(ctx context.Context, path string, body []byte, decode func([]byte) error) error {
	if ctx == nil {
		return embedding.ErrNilContext
	}
	method := http.MethodGet
	var reader io.Reader
	if body != nil {
		method = http.MethodPost
		reader = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, reader)
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return fmt.Errorf("llama.cpp %s: %w", path, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		message, err := io.ReadAll(io.LimitReader(resp.Body, 1024))
		if err != nil {
			return fmt.Errorf("llama.cpp %s: %s: %w", path, resp.Status, err)
		}
		if resp.StatusCode == http.StatusBadRequest && bytes.Contains(message, []byte("model is not loaded")) {
			return fmt.Errorf("llama.cpp %s: %s: model is not loaded; warm it up on the server", path, resp.Status)
		}
		return fmt.Errorf("llama.cpp %s: %s: %s", path, resp.Status, message)
	}
	if err := decodeResponse(resp, decode); err != nil {
		return fmt.Errorf("llama.cpp %s: %w", path, err)
	}
	return nil
}
