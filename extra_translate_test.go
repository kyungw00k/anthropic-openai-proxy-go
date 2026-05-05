package proxy

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestTranslateRequestThinkingMergesIntoChatTemplateKwargs(t *testing.T) {
	req := &AnthropicRequest{
		Model:     "m",
		MaxTokens: 10,
		Messages:  []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
		Thinking:  &AnthropicThinkingConfig{Type: "enabled", BudgetTokens: 1024},
	}
	out, _ := TranslateRequest(req, nil)
	if len(out.ChatTemplateKwargs) == 0 {
		t.Fatal("chat_template_kwargs not set")
	}
	var kw map[string]interface{}
	if err := json.Unmarshal(out.ChatTemplateKwargs, &kw); err != nil {
		t.Fatal(err)
	}
	if kw["enable_thinking"] != true {
		t.Errorf("enable_thinking missing/false: %v", kw)
	}
	if kw["thinking_budget"] != float64(1024) {
		t.Errorf("thinking_budget wrong: %v", kw["thinking_budget"])
	}
}

func TestTranslateRequestThinkingPreservesExistingKwargs(t *testing.T) {
	req := &AnthropicRequest{
		Model:              "m",
		MaxTokens:          10,
		Messages:           []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
		Thinking:           &AnthropicThinkingConfig{Type: "enabled"},
		ChatTemplateKwargs: json.RawMessage(`{"foo":"bar"}`),
	}
	out, _ := TranslateRequest(req, nil)
	var kw map[string]interface{}
	_ = json.Unmarshal(out.ChatTemplateKwargs, &kw)
	if kw["foo"] != "bar" {
		t.Errorf("existing key lost: %v", kw)
	}
	if kw["enable_thinking"] != true {
		t.Errorf("enable_thinking not added: %v", kw)
	}
}

func TestTranslateRequestThinkingDisabledNotForwarded(t *testing.T) {
	req := &AnthropicRequest{
		Model:     "m",
		MaxTokens: 10,
		Messages:  []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
		Thinking:  &AnthropicThinkingConfig{Type: "disabled"},
	}
	out, _ := TranslateRequest(req, nil)
	if len(out.ChatTemplateKwargs) != 0 {
		t.Errorf("disabled thinking should not set chat_template_kwargs: %s", out.ChatTemplateKwargs)
	}
}

func TestTranslateRequestDisableParallelToolUse(t *testing.T) {
	req := &AnthropicRequest{
		Model:     "m",
		MaxTokens: 10,
		Messages:  []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
		Tools:     []AnthropicTool{{Name: "calc", InputSchema: json.RawMessage(`{}`)}},
		ToolChoice: &AnthropicToolChoice{
			Type:                   "auto",
			DisableParallelToolUse: true,
		},
	}
	out, _ := TranslateRequest(req, nil)
	if out.ParallelToolCalls == nil || *out.ParallelToolCalls != false {
		t.Errorf("expected parallel_tool_calls=false, got %v", out.ParallelToolCalls)
	}
}

func TestTranslateRequestServerToolUseAccepted(t *testing.T) {
	body := `{
		"model":"m","max_tokens":10,
		"messages":[{"role":"assistant","content":[
			{"type":"server_tool_use","id":"st1","name":"web_search","input":{"query":"go"}}
		]},{"role":"user","content":"more"}]
	}`
	var req AnthropicRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	out, err := TranslateRequest(&req, nil)
	if err != nil {
		t.Fatalf("translate: %v", err)
	}
	b, _ := json.Marshal(out.Messages)
	// Server tool use should map to a tool_calls assistant message.
	if !strings.Contains(string(b), `"name":"web_search"`) {
		t.Errorf("server_tool_use not converted to tool_calls: %s", b)
	}
}

func TestTranslateResponseStopSequence(t *testing.T) {
	resp := &OAIResponse{
		ID: "x",
		Choices: []OAIChoice{{
			Message:      OAIMessage{Role: "assistant", Content: json.RawMessage(`"hi STOP"`)},
			FinishReason: "stop",
			StopReason:   "STOP",
		}},
	}
	a := TranslateResponse(resp, "claude")
	if a.StopReason != "stop_sequence" {
		t.Errorf("stop_reason: got %q, want stop_sequence", a.StopReason)
	}
	if a.StopSequence == nil || *a.StopSequence != "STOP" {
		t.Errorf("stop_sequence: %v", a.StopSequence)
	}
}

func TestStreamStopSequence(t *testing.T) {
	out := feed(t, "claude", []string{
		`data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hi STOP"},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop","stop_reason":"STOP"}]}`,
		`data: [DONE]`,
	})
	if !strings.Contains(out, `"stop_reason":"stop_sequence"`) {
		t.Errorf("stop_reason not stop_sequence:\n%s", out)
	}
	if !strings.Contains(out, `"stop_sequence":"STOP"`) {
		t.Errorf("stop_sequence value missing:\n%s", out)
	}
}
