package llamacpp

import (
	"bytes"
	"fmt"
	"io"
	"net/http"
	"sync"
)

const (
	maxPooledBytes   = 1 << 20
	maxResponseBytes = 32 << 20
)

var responseBuffers sync.Pool

// decode must not retain the pooled bytes after it returns.
func decodeResponse(resp *http.Response, decode func([]byte) error) error {
	if resp.ContentLength > maxResponseBytes {
		return fmt.Errorf("response exceeds %d bytes", maxResponseBytes)
	}
	buf, _ := responseBuffers.Get().(*bytes.Buffer)
	if buf == nil {
		buf = new(bytes.Buffer)
	}
	defer func() {
		if buf.Cap() <= maxPooledBytes {
			buf.Reset()
			responseBuffers.Put(buf)
		}
	}()
	if resp.ContentLength > 0 {
		// ReadFrom needs spare space for its final EOF read.
		size := min(resp.ContentLength, maxPooledBytes-bytes.MinRead)
		buf.Grow(int(size) + bytes.MinRead)
	}
	if _, err := buf.ReadFrom(io.LimitReader(resp.Body, maxResponseBytes+1)); err != nil {
		return err
	}
	if buf.Len() > maxResponseBytes {
		return fmt.Errorf("response exceeds %d bytes", maxResponseBytes)
	}
	return decode(buf.Bytes())
}
