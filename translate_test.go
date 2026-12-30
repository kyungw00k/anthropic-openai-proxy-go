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

// TestTranslateRequestToolChoiceFunctionAlias verifies that the OpenAI-style
// `{type:"function", name:"x"}` shape (sometimes sent by misconfigured SDK
// clients) is treated as an alias for `{type:"tool", name:"x"}` rather than
// being silently dropped.
func TestTranslateRequestToolChoiceFunctionAlias(t *testing.T) {
	req := &AnthropicRequest{
		Model:     "m",
		MaxTokens: 10,
		Messages:  []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
		ToolChoice: &AnthropicToolChoice{
			Type: "function",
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
		t.Fatalf("expected named tool choice for function alias, got %T", out.ToolChoice)
	}
	if named.Function.Name != "calc" {
		t.Errorf("named choice: got %+v", named)
	}
}

// TestTranslateRequestToolChoiceUnknownTypeWithName verifies that an unknown
// type field that nevertheless carries a name is best-effort routed to a
// named tool choice rather than silently falling back to "auto".
func TestTranslateRequestToolChoiceUnknownTypeWithName(t *testing.T) {
	req := &AnthropicRequest{
		Model:     "m",
		MaxTokens: 10,
		Messages:  []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
		ToolChoice: &AnthropicToolChoice{
			Type: "specific",
			Name: "calc",
		},
		Tools: []AnthropicTool{{Name: "calc", InputSchema: json.RawMessage(`{}`)}},
	}
	out, _ := TranslateRequest(req, nil)
	named, ok := out.ToolChoice.(OAINamedToolChoice)
	if !ok {
		t.Fatalf("expected named tool choice for unknown-type-with-name, got %T", out.ToolChoice)
	}
	if named.Function.Name != "calc" {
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

func TestTranslateResponseFinishReasonMapping(t *testing.T) {
	cases := []struct {
		finish string
		want   string
	}{
		{"tool_calls", "tool_use"},
		{"function_call", "tool_use"},
		{"length", "max_tokens"},
		{"content_filter", "refusal"},
		{"stop", "end_turn"},
	}
	for _, tc := range cases {
		t.Run(tc.finish, func(t *testing.T) {
			resp := &OAIResponse{
				ID: "x",
				Choices: []OAIChoice{{
					Message:      OAIMessage{Role: "assistant", Content: json.RawMessage(`"hi"`)},
					FinishReason: tc.finish,
				}},
			}
			a := TranslateResponse(resp, "claude")
			if a.StopReason != tc.want {
				t.Errorf("finish=%q: got stop_reason=%q, want %q", tc.finish, a.StopReason, tc.want)
			}
		})
	}
}

func TestTranslateResponseUpstreamModelPassthrough(t *testing.T) {
	resp := &OAIResponse{
		ID:    "x",
		Model: "served-model-x",
		Choices: []OAIChoice{{
			Message:      OAIMessage{Role: "assistant", Content: json.RawMessage(`"hi"`)},
			FinishReason: "stop",
		}},
	}
	a := TranslateResponse(resp, "claude-original")
	if a.Model != "served-model-x" {
		t.Errorf("model: got %q, want served-model-x", a.Model)
	}
}

func TestTranslateResponseUpstreamModelFallback(t *testing.T) {
	resp := &OAIResponse{
		ID: "x",
		Choices: []OAIChoice{{
			Message:      OAIMessage{Role: "assistant", Content: json.RawMessage(`"hi"`)},
			FinishReason: "stop",
		}},
	}
	a := TranslateResponse(resp, "claude-fallback")
	if a.Model != "claude-fallback" {
		t.Errorf("model: got %q, want claude-fallback", a.Model)
	}
}

func TestTranslateResponseMalformedToolCallArgs(t *testing.T) {
	resp := &OAIResponse{
		ID: "x",
		Choices: []OAIChoice{{
			Message: OAIMessage{
				Role: "assistant",
				ToolCalls: []OAIToolCall{{
					ID:   "tc1",
					Type: "function",
					Function: OAIFunction{
						Name:      "calc",
						Arguments: "{not json",
					},
				}},
			},
			FinishReason: "tool_calls",
		}},
	}
	a := TranslateResponse(resp, "claude")
	var tu *ContentBlock
	for i := range a.Content {
		if a.Content[i].Type == "tool_use" {
			tu = &a.Content[i]
			break
		}
	}
	if tu == nil {
		t.Fatalf("tool_use block missing: %+v", a.Content)
	}
	got := strings.TrimSpace(string(tu.Input))
	if got != "{}" {
		t.Errorf("malformed args: got Input=%q, want \"{}\"", got)
	}
	if strings.Contains(got, "raw") {
		t.Errorf("input should not contain raw fallback: %s", got)
	}
}

// Valid JSON that is not an object (array, string, number, null) is just as
// unusable as malformed JSON: Anthropic tool_use.input must be an object, so
// it must fall back to {} instead of passing through.
func TestTranslateResponseNonObjectToolCallArgs(t *testing.T) {
	for _, args := range []string{`[1,2]`, `"calc"`, `42`, `true`, `null`} {
		resp := &OAIResponse{
			ID: "x",
			Choices: []OAIChoice{{
				Message: OAIMessage{
					Role: "assistant",
					ToolCalls: []OAIToolCall{{
						ID:       "tc1",
						Type:     "function",
						Function: OAIFunction{Name: "calc", Arguments: args},
					}},
				},
				FinishReason: "tool_calls",
			}},
		}
		a := TranslateResponse(resp, "claude")
		var tu *ContentBlock
		for i := range a.Content {
			if a.Content[i].Type == "tool_use" {
				tu = &a.Content[i]
				break
			}
		}
		if tu == nil {
			t.Fatalf("args %s: tool_use block missing: %+v", args, a.Content)
		}
		if got := strings.TrimSpace(string(tu.Input)); got != "{}" {
			t.Errorf("args %s: got Input=%q, want \"{}\"", args, got)
		}
	}
}

func TestTranslateResponseCachedTokensMapping(t *testing.T) {
	resp := &OAIResponse{
		ID: "x",
		Choices: []OAIChoice{{
			Message:      OAIMessage{Role: "assistant", Content: json.RawMessage(`"hi"`)},
			FinishReason: "stop",
		}},
		Usage: &OAIUsage{
			PromptTokens:     100,
			CompletionTokens: 20,
			PromptTokensDetails: &OAIPromptTokensDetails{
				CachedTokens: 60,
			},
		},
	}
	a := TranslateResponse(resp, "claude")
	// Anthropic: total input = input_tokens + cache_read_input_tokens (+ cache_creation).
	if a.Usage.InputTokens != 40 {
		t.Errorf("input_tokens: got %d, want 40 (prompt_tokens minus cached_tokens)", a.Usage.InputTokens)
	}
	if a.Usage.CacheReadInputTokens == nil || *a.Usage.CacheReadInputTokens != 60 {
		t.Errorf("cache_read_input_tokens: got %v, want 60", a.Usage.CacheReadInputTokens)
	}
}

func TestTranslateResponseCachedTokensAbsent(t *testing.T) {
	resp := &OAIResponse{
		ID: "x",
		Choices: []OAIChoice{{
			Message:      OAIMessage{Role: "assistant", Content: json.RawMessage(`"hi"`)},
			FinishReason: "stop",
		}},
		Usage: &OAIUsage{PromptTokens: 100, CompletionTokens: 20},
	}
	a := TranslateResponse(resp, "claude")
	if a.Usage.CacheReadInputTokens != nil {
		t.Errorf("cache_read_input_tokens should be nil when cached_tokens absent: %v", *a.Usage.CacheReadInputTokens)
	}
}

func TestTranslateRequestToolResultIsErrorPrefixed(t *testing.T) {
	body := `{
		"model":"m","max_tokens":10,
		"messages":[{"role":"user","content":[
			{"type":"tool_result","tool_use_id":"tu1","is_error":true,"content":"file not found"}
		]}]
	}`
	var req AnthropicRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	out, err := TranslateRequest(&req, nil)
	if err != nil {
		t.Fatalf("translate: %v", err)
	}
	var toolMsg *OAIMessage
	for i := range out.Messages {
		if out.Messages[i].Role == "tool" {
			toolMsg = &out.Messages[i]
			break
		}
	}
	if toolMsg == nil {
		t.Fatalf("expected tool role message, got %+v", out.Messages)
	}
	if toolMsg.ToolCallID != "tu1" {
		t.Errorf("tool_call_id: got %q, want tu1", toolMsg.ToolCallID)
	}
	var content string
	if err := json.Unmarshal(toolMsg.Content, &content); err != nil {
		t.Fatalf("content unmarshal: %v", err)
	}
	if !strings.HasPrefix(content, "[tool_error] ") {
		t.Errorf("content should start with [tool_error] prefix, got %q", content)
	}
	if !strings.Contains(content, "file not found") {
		t.Errorf("original text missing: %q", content)
	}
}

func TestTranslateRequestToolResultIsErrorMixedContent(t *testing.T) {
	body := `{
		"model":"m","max_tokens":10,
		"messages":[{"role":"user","content":[
			{"type":"tool_result","tool_use_id":"tu1","is_error":true,"content":[
				{"type":"text","text":"boom"},
				{"type":"image","source":{"type":"url","url":"https://x/y.png"}}
			]}
		]}]
	}`
	var req AnthropicRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	out, _ := TranslateRequest(&req, nil)
	var toolMsg *OAIMessage
	for i := range out.Messages {
		if out.Messages[i].Role == "tool" {
			toolMsg = &out.Messages[i]
			break
		}
	}
	if toolMsg == nil {
		t.Fatalf("expected tool role message, got %+v", out.Messages)
	}
	var content string
	_ = json.Unmarshal(toolMsg.Content, &content)
	if !strings.HasPrefix(content, "[tool_error] ") {
		t.Errorf("mixed-content tool_result: prefix missing in %q", content)
	}
	if !strings.Contains(content, "boom") {
		t.Errorf("text segment lost: %q", content)
	}
}

func TestTranslateRequestToolResultIsErrorFalse(t *testing.T) {
	// is_error=false should NOT add a prefix.
	body := `{
		"model":"m","max_tokens":10,
		"messages":[{"role":"user","content":[
			{"type":"tool_result","tool_use_id":"tu1","is_error":false,"content":"ok"}
		]}]
	}`
	var req AnthropicRequest
	_ = json.Unmarshal([]byte(body), &req)
	out, _ := TranslateRequest(&req, nil)
	var toolMsg *OAIMessage
	for i := range out.Messages {
		if out.Messages[i].Role == "tool" {
			toolMsg = &out.Messages[i]
			break
		}
	}
	if toolMsg == nil {
		t.Fatalf("expected tool role message, got %+v", out.Messages)
	}
	var content string
	_ = json.Unmarshal(toolMsg.Content, &content)
	if strings.Contains(content, "[tool_error]") {
		t.Errorf("non-error tool_result must not be prefixed: %q", content)
	}
}
