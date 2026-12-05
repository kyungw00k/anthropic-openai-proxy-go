package proxy

import (
	"bufio"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func mustTranslate(t *testing.T, body string) *OAIRequest {
	t.Helper()
	var req AnthropicRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	out, err := TranslateRequest(&req, nil)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestMidConversationSystemMessage(t *testing.T) {
	out := mustTranslate(t, `{"model":"m","messages":[
		{"role":"user","content":"hi"},
		{"role":"system","content":"be terse"},
		{"role":"system","content":[{"type":"text","text":"and polite"}]}]}`)
	if len(out.Messages) != 3 || out.Messages[1].Role != "system" || string(out.Messages[1].Content) != `"be terse"` ||
		string(out.Messages[2].Content) != `"and polite"` {
		t.Fatalf("system messages not forwarded: %+v", out.Messages)
	}
}

func TestOutputConfigStrictAndServerTools(t *testing.T) {
	out := mustTranslate(t, `{"model":"m","messages":[{"role":"user","content":"hi"}],
		"output_config":{"effort":"xhigh","format":{"type":"json_schema","schema":{"type":"object"}}},
		"tools":[{"type":"web_search_20250305","name":"web_search"},
		         {"name":"f","input_schema":{"type":"object"},"strict":true}]}`)
	var rf struct {
		Type       string `json:"type"`
		JSONSchema struct {
			Schema json.RawMessage `json:"schema"`
		} `json:"json_schema"`
	}
	if err := json.Unmarshal(out.ResponseFormat, &rf); err != nil || rf.Type != "json_schema" || string(rf.JSONSchema.Schema) != `{"type":"object"}` {
		t.Errorf("response_format: %s", out.ResponseFormat)
	}
	if out.ReasoningEffort != "" {
		t.Errorf("reasoning_effort must be opt-in, got %q", out.ReasoningEffort)
	}
	if len(out.Tools) != 1 || out.Tools[0].Function.Name != "f" || out.Tools[0].Function.Strict == nil || !*out.Tools[0].Function.Strict {
		t.Errorf("tools: %+v", out.Tools)
	}
}

func TestReasoningEffortOptInAndRetryAfter(t *testing.T) {
	var got OAIRequest
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewDecoder(r.Body).Decode(&got) //nolint:errcheck
		w.Header().Set("Retry-After", "7")
		w.WriteHeader(http.StatusTooManyRequests)
		fmt.Fprint(w, `{"error":{"message":"slow down"}}`)
	}))
	defer up.Close()
	px := httptest.NewServer(NewServer(up.URL, "k", WithReasoningEffort(true)).Handler())
	defer px.Close()

	resp, err := http.Post(px.URL+"/v1/messages", "application/json", strings.NewReader(
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"output_config":{"effort":"max"}}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var e ErrorResponse
	json.NewDecoder(resp.Body).Decode(&e) //nolint:errcheck
	if got.ReasoningEffort != "high" {
		t.Errorf("reasoning_effort: got %q, want high", got.ReasoningEffort)
	}
	if resp.StatusCode != 429 || resp.Header.Get("Retry-After") != "7" || e.Error.Message != "slow down" {
		t.Errorf("status=%d retry-after=%q message=%q", resp.StatusCode, resp.Header.Get("Retry-After"), e.Error.Message)
	}
}

func TestResponseKeepsTextWithToolCalls(t *testing.T) {
	r := TranslateResponse(&OAIResponse{Choices: []OAIChoice{{Message: OAIMessage{
		Content:   json.RawMessage(`"let me check"`),
		ToolCalls: []OAIToolCall{{ID: "t", Function: OAIFunction{Name: "f", Arguments: "{}"}}},
	}}}}, "m")
	if len(r.Content) != 2 || r.Content[0].Text != "let me check" || r.Content[1].Type != "tool_use" {
		t.Fatalf("content: %+v", r.Content)
	}
}

func streamAll(st *StreamState, chunks ...string) string {
	out := ""
	for _, c := range chunks {
		out += TranslateStreamChunk("data: "+c, "m", st)
	}
	return out
}

func TestStreamTextAfterToolIsClosed(t *testing.T) {
	out := streamAll(NewStreamState(),
		`{"id":"x","choices":[{"delta":{"tool_calls":[{"index":0,"id":"t1","function":{"name":"f","arguments":"{}"}}]}}]}`,
		`{"id":"x","choices":[{"delta":{"content":"after"}}]}`,
		`[DONE]`)
	starts, stops := strings.Count(out, "event: content_block_start"), strings.Count(out, "event: content_block_stop")
	if starts != 2 || stops != 2 {
		t.Fatalf("starts=%d stops=%d\n%s", starts, stops, out)
	}
}

func TestStreamUsageExcludesCachedTokens(t *testing.T) {
	out := streamAll(NewStreamState(),
		`{"id":"x","choices":[{"delta":{"content":"hi"}}]}`,
		`{"id":"x","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":60}}}`,
		`[DONE]`)
	if !strings.Contains(out, `"usage":{"input_tokens":40,"output_tokens":5,"cache_read_input_tokens":60}`) {
		t.Fatalf("message_delta usage wrong:\n%s", out)
	}
}

func TestStreamOmitThinking(t *testing.T) {
	st := NewStreamState()
	st.OmitThinking = true
	out := streamAll(st,
		`{"id":"x","choices":[{"delta":{"reasoning_content":"secret"}}]}`,
		`{"id":"x","choices":[{"delta":{"content":"hi"}}]}`,
		`[DONE]`)
	if strings.Contains(out, "secret") || !strings.Contains(out, "signature_delta") {
		t.Fatalf("omitted display leaked thinking or lost signature:\n%s", out)
	}
}

func TestPassthroughFlushesAndForwards(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/base/v1/messages" || r.Header.Get("x-api-key") != "k" ||
			r.Header.Get("Authorization") != "" || r.Header.Get("anthropic-beta") != "b1" {
			http.Error(w, "bad forward: "+r.URL.Path, http.StatusTeapot)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "event: ping\ndata: {}\n\n")
		w.(http.Flusher).Flush()
		time.Sleep(500 * time.Millisecond)
		fmt.Fprint(w, "event: message_stop\ndata: {}\n\n")
	}))
	defer up.Close()
	px := httptest.NewServer(NewPassthroughServer(up.URL+"/base", "k").Handler())
	defer px.Close()

	req, _ := http.NewRequest("POST", px.URL+"/v1/messages", strings.NewReader(`{}`))
	req.Header.Set("Authorization", "Bearer client")
	req.Header.Set("anthropic-beta", "b1")
	start := time.Now()
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("status %d", resp.StatusCode)
	}
	line, _ := bufio.NewReader(resp.Body).ReadString('\n')
	if d := time.Since(start); line != "event: ping\n" || d > 300*time.Millisecond {
		t.Fatalf("first event %q arrived after %v; want it before the upstream finishes", line, d)
	}
}

func TestCountTokensEstimateWithoutTokenize(t *testing.T) {
	up := httptest.NewServer(http.NotFoundHandler())
	defer up.Close()
	px := httptest.NewServer(NewServer(up.URL+"/v1/chat/completions", "k").Handler())
	defer px.Close()
	resp, err := http.Post(px.URL+"/v1/messages/count_tokens", "application/json", strings.NewReader(
		`{"model":"m","messages":[{"role":"user","content":"`+strings.Repeat("word ", 200)+`"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var out AnthropicCountTokensResponse
	json.NewDecoder(resp.Body).Decode(&out) //nolint:errcheck
	if resp.StatusCode != 200 || out.InputTokens < 200 {
		t.Fatalf("status=%d input_tokens=%d", resp.StatusCode, out.InputTokens)
	}
}
