package proxy

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// ── helpers ──────────────────────────────────────────────────────────────────

func newAnthropicBody(stream bool) string {
	streamStr := "false"
	if stream {
		streamStr = "true"
	}
	return fmt.Sprintf(`{
		"model": "claude-3-5-sonnet-20241022",
		"max_tokens": 64,
		"stream": %s,
		"messages": [{"role": "user", "content": "hello"}]
	}`, streamStr)
}

// newAnthropicBodyWithTools is like newAnthropicBody but declares a function
// tool, so the translated upstream request carries a non-empty tools array.
func newAnthropicBodyWithTools(stream bool) string {
	streamStr := "false"
	if stream {
		streamStr = "true"
	}
	return fmt.Sprintf(`{
		"model": "claude-3-5-sonnet-20241022",
		"max_tokens": 64,
		"stream": %s,
		"tools": [{
			"name": "get_weather",
			"description": "Get current weather",
			"input_schema": {
				"type": "object",
				"properties": {"location": {"type": "string"}},
				"required": ["location"]
			}
		}],
		"messages": [{"role": "user", "content": "weather in seoul"}]
	}`, streamStr)
}

func postMessages(t *testing.T, handler http.Handler, body string, headers map[string]string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest("POST", "/v1/messages", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	rr := httptest.NewRecorder()
	handler.ServeHTTP(rr, req)
	return rr
}

// ── TestPassthroughNonStreaming ───────────────────────────────────────────────

func TestPassthroughNonStreaming(t *testing.T) {
	upstreamBody := `{"id":"msg_001","type":"message","role":"assistant","content":[{"type":"text","text":"hi"}],"model":"claude-3-5-sonnet-20241022","stop_reason":"end_turn","usage":{"input_tokens":5,"output_tokens":3}}`

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reqBody, _ := io.ReadAll(r.Body)
		defer r.Body.Close()

		if !json.Valid(reqBody) {
			t.Error("upstream received invalid JSON")
		}

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(upstreamBody)) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewPassthroughServer(upstream.URL, "test-key")
	rr := postMessages(t, srv.Handler(), newAnthropicBody(false), nil)

	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d; body: %s", rr.Code, rr.Body.String())
	}

	got := strings.TrimSpace(rr.Body.String())
	if got != upstreamBody {
		t.Errorf("response body mismatch\ngot:  %s\nwant: %s", got, upstreamBody)
	}
}

// ── TestPassthroughStreaming ──────────────────────────────────────────────────

func TestPassthroughStreaming(t *testing.T) {
	sseEvents := "event: message_start\ndata: {\"type\":\"message_start\"}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(sseEvents)) //nolint:errcheck
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}))
	defer upstream.Close()

	srv := NewPassthroughServer(upstream.URL, "test-key")
	rr := postMessages(t, srv.Handler(), newAnthropicBody(true), nil)

	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d; body: %s", rr.Code, rr.Body.String())
	}

	got := rr.Body.String()
	if !strings.Contains(got, "message_start") {
		t.Errorf("SSE response missing message_start; got: %q", got)
	}
	if !strings.Contains(got, "message_stop") {
		t.Errorf("SSE response missing message_stop; got: %q", got)
	}
}

// ── TestPassthroughHeaders ────────────────────────────────────────────────────

func TestPassthroughHeaders(t *testing.T) {
	var capturedAPIKey, capturedVersion, capturedBeta string

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		capturedAPIKey = r.Header.Get("x-api-key")
		capturedVersion = r.Header.Get("anthropic-version")
		capturedBeta = r.Header.Get("anthropic-beta")

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"id":"msg_001","type":"message","role":"assistant","content":[],"model":"claude-3-5-sonnet-20241022","stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewPassthroughServer(upstream.URL, "sk-ant-test")
	headers := map[string]string{
		"anthropic-version": "2023-06-01",
		"anthropic-beta":    "tools-2024-04-04",
	}
	rr := postMessages(t, srv.Handler(), newAnthropicBody(false), headers)
	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rr.Code)
	}

	if capturedAPIKey != "sk-ant-test" {
		t.Errorf("x-api-key: got %q, want %q", capturedAPIKey, "sk-ant-test")
	}
	if capturedVersion != "2023-06-01" {
		t.Errorf("anthropic-version: got %q, want %q", capturedVersion, "2023-06-01")
	}
	if capturedBeta != "tools-2024-04-04" {
		t.Errorf("anthropic-beta: got %q, want %q", capturedBeta, "tools-2024-04-04")
	}
}

// ── TestTranslateModeUnchanged ────────────────────────────────────────────────

func TestTranslateModeUnchanged(t *testing.T) {
	var capturedRequest map[string]interface{}

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		json.Unmarshal(body, &capturedRequest) //nolint:errcheck

		oaiResp := `{
			"id": "chatcmpl-001",
			"object": "chat.completion",
			"choices": [{
				"index": 0,
				"message": {"role": "assistant", "content": "Hello!"},
				"finish_reason": "stop"
			}],
			"usage": {"prompt_tokens": 5, "completion_tokens": 3}
		}`
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(oaiResp)) //nolint:errcheck
	}))
	defer upstream.Close()

	gatewayURL := upstream.URL + "/v1/chat/completions"
	srv := NewServer(gatewayURL, "")
	rr := postMessages(t, srv.Handler(), newAnthropicBody(false), nil)

	if rr.Code != http.StatusOK {
		t.Fatalf("translate mode: expected 200, got %d; body: %s", rr.Code, rr.Body.String())
	}

	var resp map[string]interface{}
	if err := json.NewDecoder(rr.Body).Decode(&resp); err != nil {
		t.Fatalf("failed to decode response: %v", err)
	}
	if resp["type"] != "message" {
		t.Errorf("expected Anthropic response type=message, got %v", resp["type"])
	}

	if capturedRequest == nil {
		t.Fatal("upstream never received a request")
	}
	if _, ok := capturedRequest["messages"]; !ok {
		t.Error("upstream request missing 'messages' field (expected OpenAI format)")
	}
	if model, ok := capturedRequest["model"].(string); !ok || model == "" {
		t.Error("upstream request missing 'model' field")
	}
}

// ── TestModelMapping ─────────────────────────────────────────────────────────

func TestModelMapping(t *testing.T) {
	var capturedModel string

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req map[string]interface{}
		json.Unmarshal(body, &req) //nolint:errcheck
		if m, ok := req["model"].(string); ok {
			capturedModel = m
		}

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"id":"chatcmpl-001","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`)) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewServer(upstream.URL+"/v1/chat/completions", "", WithModelMap(map[string]string{
		"claude-3-5-sonnet-20241022": "gpt-4o",
	}))

	postMessages(t, srv.Handler(), newAnthropicBody(false), nil)

	if capturedModel != "gpt-4o" {
		t.Errorf("expected model 'gpt-4o', got %q", capturedModel)
	}
}

// ── TestTranslateStreamingEOFFlushesCloseEvents ──────────────────────────────
//
// H5 regression test: when the upstream OpenAI-style server closes the body
// without sending a [DONE] sentinel (vLLM abort, network reset), the proxy
// must still emit a complete `message_delta` + `message_stop` sequence so
// SDK clients don't hang.
func TestTranslateStreamingEOFFlushesCloseEvents(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		// Emit one content chunk and a finish_reason chunk, then close
		// without sending `data: [DONE]\n\n`.
		w.Write([]byte("data: {\"id\":\"c1\",\"model\":\"served-x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"\"}]}\n\n")) //nolint:errcheck
		w.Write([]byte("data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"))                                       //nolint:errcheck
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}))
	defer upstream.Close()

	srv := NewServer(upstream.URL+"/v1/chat/completions", "")
	rr := postMessages(t, srv.Handler(), newAnthropicBody(true), nil)

	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d; body: %s", rr.Code, rr.Body.String())
	}
	got := rr.Body.String()
	if !strings.Contains(got, "event: message_start") {
		t.Errorf("missing message_start in EOF stream:\n%s", got)
	}
	if !strings.Contains(got, "event: message_delta") {
		t.Errorf("missing message_delta after EOF (client would hang):\n%s", got)
	}
	if !strings.Contains(got, "event: message_stop") {
		t.Errorf("missing message_stop after EOF (client would hang):\n%s", got)
	}
	// Upstream model should propagate.
	if !strings.Contains(got, `"model":"served-x"`) {
		t.Errorf("upstream model not propagated to message_start:\n%s", got)
	}
}

// ── TestStreamMultilineDataFieldConcatenation ────────────────────────────────
//
// M6 regression: SSE spec allows a single event's data to be split across
// multiple `data:` lines, joined by "\n" before dispatch. We must
// reassemble the JSON before parsing rather than treat each line as its
// own event.
func TestStreamMultilineDataFieldConcatenation(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		// One logical event whose JSON body is split across two `data:`
		// lines. After concatenation: {"id":"c1","model":"served-x","choices":[...]}
		w.Write([]byte("data: {\"id\":\"c1\",\"model\":\"served-x\",\n")) //nolint:errcheck
		w.Write([]byte("data: \"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n")) //nolint:errcheck
		// finish_reason in a single-line event
		w.Write([]byte("data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")) //nolint:errcheck
		w.Write([]byte("data: [DONE]\n\n")) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewServer(upstream.URL+"/v1/chat/completions", "")
	rr := postMessages(t, srv.Handler(), newAnthropicBody(true), nil)

	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d; body: %s", rr.Code, rr.Body.String())
	}
	got := rr.Body.String()
	if !strings.Contains(got, "event: message_start") {
		t.Errorf("multi-line data: not parsed (no message_start):\n%s", got)
	}
	if !strings.Contains(got, `"model":"served-x"`) {
		t.Errorf("upstream model lost from multi-line data: event:\n%s", got)
	}
	if !strings.Contains(got, "hello") {
		t.Errorf("content delta lost from multi-line data: event:\n%s", got)
	}
	if !strings.Contains(got, "event: message_stop") {
		t.Errorf("stream not closed cleanly:\n%s", got)
	}
}

// ── TestStreamSSECommentLinesIgnored ─────────────────────────────────────────
//
// SSE keep-alive comment lines (`: ping`) must be ignored, not parsed as
// data.
func TestStreamSSECommentLinesIgnored(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(": keep-alive\n\n"))                                                                    //nolint:errcheck
		w.Write([]byte("data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"}}]}\n\n")) //nolint:errcheck
		w.Write([]byte(": another comment\n\n"))                                                               //nolint:errcheck
		w.Write([]byte("data: [DONE]\n\n"))                                                                    //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewServer(upstream.URL+"/v1/chat/completions", "")
	rr := postMessages(t, srv.Handler(), newAnthropicBody(true), nil)

	got := rr.Body.String()
	if strings.Contains(got, "keep-alive") {
		t.Errorf("SSE comment should not surface in output:\n%s", got)
	}
	if !strings.Contains(got, "event: message_stop") {
		t.Errorf("stream did not complete:\n%s", got)
	}
}

// ── TestHealthEndpoint ───────────────────────────────────────────────────────

func TestHealthEndpoint(t *testing.T) {
	srv := NewServer("http://localhost", "")
	req := httptest.NewRequest("GET", "/health", nil)
	rr := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rr, req)

	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rr.Code)
	}
	if !strings.Contains(rr.Body.String(), `"ok"`) {
		t.Errorf("expected ok status, got %s", rr.Body.String())
	}
}

// ── TestToolStreamForwarding ─────────────────────────────────────────────────
//
// GLM-5.2 only streams tool-call parameters as standard OpenAI
// delta.tool_calls fragments when `tool_stream` is set alongside `stream`.
// WithToolStream opts the proxy into forwarding that field — but only for a
// streaming request that actually carries tools. Default behavior leaves it
// off so non-GLM backends never see the non-standard parameter.
func TestToolStreamForwarding(t *testing.T) {
	noop := func(s *Server) {} // stands in for "no option"
	cases := []struct {
		name        string
		opt         Option
		body        string
		wantPresent bool
		wantValue   bool
	}{
		{
			name:        "enabled streaming with tools forwards tool_stream=true",
			opt:         WithToolStream(true),
			body:        newAnthropicBodyWithTools(true),
			wantPresent: true,
			wantValue:   true,
		},
		{
			name:        "default (opt-in) omits tool_stream",
			opt:         noop,
			body:        newAnthropicBodyWithTools(true),
			wantPresent: false,
		},
		{
			name:        "enabled non-streaming with tools omits tool_stream",
			opt:         WithToolStream(true),
			body:        newAnthropicBodyWithTools(false),
			wantPresent: false,
		},
		{
			name:        "enabled streaming without tools omits tool_stream",
			opt:         WithToolStream(true),
			body:        newAnthropicBody(true),
			wantPresent: false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var capturedReq map[string]interface{}
			var rawBody string

			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				rawBody = string(body)
				json.Unmarshal(body, &capturedReq) //nolint:errcheck

				isStream := false
				if s, ok := capturedReq["stream"].(bool); ok {
					isStream = s
				}
				if isStream {
					w.Header().Set("Content-Type", "text/event-stream")
					w.WriteHeader(http.StatusOK)
					w.Write([]byte("data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")) //nolint:errcheck
					w.Write([]byte("data: [DONE]\n\n"))                                                                               //nolint:errcheck
					return
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				w.Write([]byte(`{"id":"c1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`)) //nolint:errcheck
			}))
			defer upstream.Close()

			srv := NewServer(upstream.URL+"/v1/chat/completions", "", tc.opt)
			rr := postMessages(t, srv.Handler(), tc.body, nil)
			if rr.Code != http.StatusOK {
				t.Fatalf("expected 200, got %d; body: %s", rr.Code, rr.Body.String())
			}

			got, present := capturedReq["tool_stream"]
			if present != tc.wantPresent {
				t.Fatalf("tool_stream presence: got %v, want %v; upstream body: %s", present, tc.wantPresent, rawBody)
			}
			if present && got != tc.wantValue {
				t.Errorf("tool_stream value: got %v, want %v", got, tc.wantValue)
			}
		})
	}
}
