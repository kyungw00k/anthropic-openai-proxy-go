package proxy

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

// gzipTestBody returns an Anthropic request large enough to clear
// gzipMinBodySize after translation.
func gzipTestBody() string {
	padding := strings.Repeat("x", 4096)
	return `{
		"model": "claude-3-5-sonnet-20241022",
		"max_tokens": 16,
		"stream": false,
		"messages": [{"role": "user", "content": "hello ` + padding + `"}]
	}`
}

func oaiCompletionBody() string {
	return `{"id":"1","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2}}`
}

// gzipped compresses b and returns the bytes plus a ready-to-use buffer.
func gzipped(t *testing.T, b string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	if _, err := zw.Write([]byte(b)); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// TestGzipInboundTranslate verifies that a client sending a gzipped request
// body (Content-Encoding: gzip) gets normal translate-mode service.
func TestGzipInboundTranslate(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req map[string]any
		if err := json.Unmarshal(body, &req); err != nil {
			t.Errorf("upstream received unparseable JSON: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(oaiCompletionBody())) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewServer(upstream.URL, "")
	req := httptest.NewRequest("POST", "/v1/messages", bytes.NewReader(gzipped(t, gzipTestBody())))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Content-Encoding", "gzip")
	rr := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body: %s", rr.Code, rr.Body.String())
	}
	if !strings.Contains(rr.Body.String(), `"type":"message"`) {
		t.Fatalf("expected anthropic message in response, got: %s", rr.Body.String())
	}
}

// TestGzipPassthroughForwardsContentEncoding verifies passthrough mode keeps
// the gzipped bytes and forwards the Content-Encoding header (rather than
// decoding and silently dropping the header).
func TestGzipPassthroughForwardsContentEncoding(t *testing.T) {
	var gotEncoding, gotBody string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		gotEncoding = r.Header.Get("Content-Encoding")
		gotBody = string(body)
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"type":"message"}`)) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewPassthroughServer(upstream.URL, "")
	gz := gzipped(t, gzipTestBody())
	req := httptest.NewRequest("POST", "/v1/messages", bytes.NewReader(gz))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Content-Encoding", "gzip")
	rr := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rr.Code)
	}
	if gotEncoding != "gzip" {
		t.Errorf("upstream Content-Encoding = %q, want gzip", gotEncoding)
	}
	if gotBody != string(gz) {
		t.Error("passthrough must forward the original (still gzipped) bytes")
	}
}

// TestGzipAutoFallbackOnRejection drives the auto mode against an upstream
// that rejects compressed bodies with 400 (FastAPI-style): the proxy must
// retry uncompressed, succeed, and cache the negative decision.
func TestGzipAutoFallbackOnRejection(t *testing.T) {
	var calls atomic.Int64
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Content-Encoding") == "gzip" {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":{"message":"body is not valid JSON"}}`)) //nolint:errcheck
			return
		}
		calls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(oaiCompletionBody())) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewServer(upstream.URL, "", WithRequestGzip(GzipRequestAuto))

	// First request: probe with gzip, expect transparent fallback to 200.
	rr := postMessages(t, srv.Handler(), gzipTestBody(), nil)
	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 after fallback; body: %s", rr.Code, rr.Body.String())
	}

	// Second request: decision cached — the upstream must see exactly one
	// more request, uncompressed.
	before := calls.Load()
	rr = postMessages(t, srv.Handler(), gzipTestBody(), nil)
	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rr.Code)
	}
	if got := calls.Load() - before; got != 1 {
		t.Errorf("cached-decision request hit upstream %d times, want 1", got)
	}
	srv.gzipMu.Lock()
	probed, works := srv.gzipProbed, srv.gzipWorks
	srv.gzipMu.Unlock()
	if !probed || works {
		t.Errorf("gzip decision = (probed=%v, works=%v), want (true, false)", probed, works)
	}
}

// TestGzipAutoCachesSuccess verifies auto mode keeps compressing once the
// upstream accepts a gzipped body.
func TestGzipAutoCachesSuccess(t *testing.T) {
	var compressed atomic.Int64
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Content-Encoding") == "gzip" {
			compressed.Add(1)
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(oaiCompletionBody())) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewServer(upstream.URL, "", WithRequestGzip(GzipRequestAuto))
	for range 2 {
		rr := postMessages(t, srv.Handler(), gzipTestBody(), nil)
		if rr.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rr.Code)
		}
	}
	if got := compressed.Load(); got != 2 {
		t.Errorf("upstream saw %d compressed requests, want 2", got)
	}
}

// TestGzipOnSurfacesRejection verifies the deterministic mode: no retry, the
// upstream 400 reaches the client untouched.
func TestGzipOnSurfacesRejection(t *testing.T) {
	var calls atomic.Int64
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusBadRequest)
		w.Write([]byte(`{"error":{"message":"bad encoding"}}`)) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewServer(upstream.URL, "", WithRequestGzip(GzipRequestOn))
	rr := postMessages(t, srv.Handler(), gzipTestBody(), nil)
	if rr.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400 (surfaced, not retried)", rr.Code)
	}
	if got := calls.Load(); got != 1 {
		t.Errorf("upstream called %d times, want 1 (no retry in On mode)", got)
	}
}

// TestGzipSkipsSmallBodies verifies the size threshold: tiny requests go out
// uncompressed even in On mode.
func TestGzipSkipsSmallBodies(t *testing.T) {
	var sawEncoding string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sawEncoding = r.Header.Get("Content-Encoding")
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(oaiCompletionBody())) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewServer(upstream.URL, "", WithRequestGzip(GzipRequestOn))
	rr := postMessages(t, srv.Handler(), newAnthropicBody(false), nil)
	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rr.Code)
	}
	if sawEncoding == "gzip" {
		t.Error("small body should not be compressed")
	}
}

// TestGunzipBodyRejectsGarbage guards the inbound decode path.
func TestGunzipBodyRejectsGarbage(t *testing.T) {
	if _, err := gunzipBody([]byte("not gzip")); err == nil {
		t.Error("expected error for non-gzip input")
	}
}
