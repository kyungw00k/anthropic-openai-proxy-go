package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestCountTokensTranslateMode(t *testing.T) {
	var capturedPath string
	var capturedBody map[string]interface{}

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		capturedPath = r.URL.Path
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &capturedBody)
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"count":42,"max_model_len":8192,"tokens":[1,2,3]}`)) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewServer(upstream.URL+"/v1/chat/completions", "")
	body := `{
		"model":"claude",
		"messages":[{"role":"user","content":"hi"}]
	}`
	req := httptest.NewRequest("POST", "/v1/messages/count_tokens", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rr.Code, rr.Body.String())
	}
	if capturedPath != "/v1/tokenize" {
		t.Errorf("upstream path: got %q, want /v1/tokenize", capturedPath)
	}
	if capturedBody["model"] != "claude" {
		t.Errorf("forwarded model: %v", capturedBody["model"])
	}
	if _, ok := capturedBody["messages"]; !ok {
		t.Error("messages field missing in forwarded body")
	}

	var resp AnthropicCountTokensResponse
	if err := json.NewDecoder(rr.Body).Decode(&resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if resp.InputTokens != 42 {
		t.Errorf("input_tokens: got %d, want 42", resp.InputTokens)
	}
	// Per Anthropic spec, the response is just `{input_tokens}`. Our translate
	// path must not emit the vLLM-specific context_management extension.
	if resp.ContextManagement != nil {
		t.Errorf("context_management should be omitted in translate mode: %+v", resp.ContextManagement)
	}
}

func TestCountTokensPassthroughMode(t *testing.T) {
	var capturedPath string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		capturedPath = r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"input_tokens":99}`)) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewPassthroughServer(upstream.URL, "sk-ant-x")
	body := `{"model":"claude","messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest("POST", "/v1/messages/count_tokens", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rr.Code, rr.Body.String())
	}
	if capturedPath != "/v1/messages/count_tokens" {
		t.Errorf("upstream path: got %q, want /v1/messages/count_tokens", capturedPath)
	}
	if !strings.Contains(rr.Body.String(), `"input_tokens":99`) {
		t.Errorf("body not forwarded: %s", rr.Body.String())
	}
}
