package proxy

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestTranslateRequestToolChoice(t *testing.T) {
	tests := []struct {
		name   string
		choice *AnthropicToolChoice
		want   interface{}
	}{
		{"auto", &AnthropicToolChoice{Type: "auto"}, "auto"},
		{"any", &AnthropicToolChoice{Type: "any"}, "required"},
		{"none", &AnthropicToolChoice{Type: "none"}, "none"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req := &AnthropicRequest{
				Model:      "m",
				MaxTokens:  10,
				Messages:   []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
				ToolChoice: tt.choice,
				Tools: []AnthropicTool{
					{Name: "calc", InputSchema: json.RawMessage(`{"type":"object"}`)},
				},
			}
			out, err := TranslateRequest(req, nil)
			if err != nil {
				t.Fatalf("translate: %v", err)
			}
			if out.ToolChoice != tt.want {
				t.Errorf("tool_choice: got %v, want %v", out.ToolChoice, tt.want)
			}
		})
	}
}

func TestTranslateRequestToolChoiceNamed(t *testing.T) {
	req := &AnthropicRequest{
		Model:     "m",
		MaxTokens: 10,
		Messages:  []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
		ToolChoice: &AnthropicToolChoice{
			Type: "tool",
			Name: "calc",
		},
		Tools: []AnthropicTool{{Name: "calc", InputSchema: json.RawMessage(`{}`)}},
	}
	out, err := TranslateRequest(req, nil)
	if err != nil {
		t.Fatalf("translate: %v", err)
	}
	named, ok := out.ToolChoice.(OAINamedToolChoice)
	if !ok {
		t.Fatalf("expected named tool choice, got %T", out.ToolChoice)
	}
	if named.Type != "function" || named.Function.Name != "calc" {
		t.Errorf("named choice: got %+v", named)
	}
}

func TestTranslateRequestToolsDefaultChoice(t *testing.T) {
	req := &AnthropicRequest{
		Model:     "m",
		MaxTokens: 10,
		Messages:  []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
		Tools:     []AnthropicTool{{Name: "calc", InputSchema: json.RawMessage(`{}`)}},
	}
	out, _ := TranslateRequest(req, nil)
	if out.ToolChoice != "auto" {
		t.Errorf("with tools and no choice, want auto, got %v", out.ToolChoice)
	}
}

func TestTranslateRequestPassthroughFields(t *testing.T) {
	tk := 40
	req := &AnthropicRequest{
		Model:              "m",
		MaxTokens:          10,
		Messages:           []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
		TopK:               &tk,
		Metadata:           json.RawMessage(`{"user_id":"x"}`),
		ChatTemplateKwargs: json.RawMessage(`{"enable_thinking":true}`),
		KVTransferParams:   json.RawMessage(`{"foo":"bar"}`),
	}
	out, _ := TranslateRequest(req, nil)
	if out.TopK == nil || *out.TopK != 40 {
		t.Errorf("top_k not forwarded: %v", out.TopK)
	}
	if string(out.Metadata) != `{"user_id":"x"}` {
		t.Errorf("metadata not forwarded: %s", out.Metadata)
	}
	if string(out.ChatTemplateKwargs) != `{"enable_thinking":true}` {
		t.Errorf("chat_template_kwargs not forwarded: %s", out.ChatTemplateKwargs)
	}
	if string(out.KVTransferParams) != `{"foo":"bar"}` {
		t.Errorf("kv_transfer_params not forwarded: %s", out.KVTransferParams)
	}
}

func TestTranslateRequestStreamOptions(t *testing.T) {
	req := &AnthropicRequest{
		Model:     "m",
		MaxTokens: 10,
		Stream:    true,
		Messages:  []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
	}
	out, _ := TranslateRequest(req, nil)
	if !out.Stream {
		t.Fatal("stream not set")
	}
	if out.StreamOptions == nil || !out.StreamOptions.IncludeUsage {
		t.Errorf("stream_options.include_usage not set: %+v", out.StreamOptions)
	}
}

func TestTranslateRequestImageURLSource(t *testing.T) {
	body := `{
		"model":"m","max_tokens":10,
		"messages":[{"role":"user","content":[
			{"type":"image","source":{"type":"url","url":"https://x/y.png"}},
			{"type":"text","text":"describe"}
		]}]
	}`
	var req AnthropicRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	out, _ := TranslateRequest(&req, nil)
	b, _ := json.Marshal(out.Messages)
	if !strings.Contains(string(b), "https://x/y.png") {
		t.Errorf("URL image source not propagated: %s", b)
	}
}

func TestTranslateRequestImageBase64Source(t *testing.T) {
	body := `{
		"model":"m","max_tokens":10,
		"messages":[{"role":"user","content":[
			{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}
		]}]
	}`
	var req AnthropicRequest
	_ = json.Unmarshal([]byte(body), &req)
	out, _ := TranslateRequest(&req, nil)
	b, _ := json.Marshal(out.Messages)
	if !strings.Contains(string(b), "data:image/png;base64,AAAA") {
		t.Errorf("base64 data URI missing: %s", b)
	}
}

func TestTranslateRequestRedactedThinkingAccepted(t *testing.T) {
	body := `{
		"model":"m","max_tokens":10,
		"messages":[
			{"role":"assistant","content":[
				{"type":"redacted_thinking","data":"opaque"},
				{"type":"text","text":"answer"}
			]},
			{"role":"user","content":"more"}
		]
	}`
	var req AnthropicRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	out, err := TranslateRequest(&req, nil)
	if err != nil {
		t.Fatalf("translate: %v", err)
	}
	// Assistant message should keep "answer" but drop redacted_thinking.
	b, _ := json.Marshal(out.Messages)
	if strings.Contains(string(b), "opaque") {
		t.Errorf("redacted_thinking data leaked into OpenAI request: %s", b)
	}
	if !strings.Contains(string(b), "answer") {
		t.Errorf("answer text missing: %s", b)
	}
}

func TestTranslateRequestSystemStripsBillingHeader(t *testing.T) {
	body := `{
		"model":"m","max_tokens":10,
		"system":[
			{"type":"text","text":"x-anthropic-billing-header: abc123\nrest"},
			{"type":"text","text":"You are helpful."}
		],
		"messages":[{"role":"user","content":"hi"}]
	}`
	var req AnthropicRequest
	_ = json.Unmarshal([]byte(body), &req)
	out, _ := TranslateRequest(&req, nil)
	if len(out.Messages) == 0 || out.Messages[0].Role != "system" {
		t.Fatalf("system message missing: %+v", out.Messages)
	}
	var sys string
	_ = json.Unmarshal(out.Messages[0].Content, &sys)
	if strings.Contains(sys, "x-anthropic-billing-header") {
		t.Errorf("billing header not stripped: %s", sys)
	}
	if !strings.Contains(sys, "You are helpful.") {
		t.Errorf("legitimate system text missing: %s", sys)
	}
}

func TestTranslateResponseThinkingBlockSignature(t *testing.T) {
	resp := &OAIResponse{
		ID: "x",
		Choices: []OAIChoice{{
			Message: OAIMessage{
				Role:             "assistant",
				ReasoningContent: "let me think",
				Content:          json.RawMessage(`"final"`),
			},
			FinishReason: "stop",
		}},
	}
	a := TranslateResponse(resp, "claude")
	if len(a.Content) < 2 {
		t.Fatalf("expected at least 2 blocks, got %+v", a.Content)
	}
	if a.Content[0].Type != "thinking" {
		t.Errorf("first block type: %s", a.Content[0].Type)
	}
	if a.Content[0].Thinking != "let me think" {
		t.Errorf("thinking field: %q", a.Content[0].Thinking)
	}
	if a.Content[0].Text != "" {
		t.Errorf("text should be empty on thinking block: %q", a.Content[0].Text)
	}
	if len(a.Content[0].Signature) != 32 {
		t.Errorf("signature should be 32 hex chars, got %q", a.Content[0].Signature)
	}
}

func TestTranslateResponseReasoningField(t *testing.T) {
	// `reasoning` (vLLM convention) should also be picked up.
	resp := &OAIResponse{
		ID: "x",
		Choices: []OAIChoice{{
			Message:      OAIMessage{Role: "assistant", Reasoning: "via vllm field"},
			FinishReason: "stop",
		}},
	}
	a := TranslateResponse(resp, "claude")
	if a.Content[0].Type != "thinking" || a.Content[0].Thinking != "via vllm field" {
		t.Errorf("reasoning fallback failed: %+v", a.Content[0])
	}
}
