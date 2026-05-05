package proxy

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// ── error mapping (newly added codes) ──────────────────────────────────────

func TestErrorTypeForStatusNewCodes(t *testing.T) {
	cases := map[int]string{
		402: "billing_error",
		413: "request_too_large",
		504: "timeout_error",
	}
	for code, want := range cases {
		if got := errorTypeForStatus(code); got != want {
			t.Errorf("status %d: got %q, want %q", code, got, want)
		}
	}
}

// ── /v1/models response shape ──────────────────────────────────────────────

func TestTranslateModelListPopulatesRequiredFields(t *testing.T) {
	in := &OAIModelList{
		Object: "list",
		Data: []OAIModel{
			{ID: "llama3.1:70b", Object: "model", Created: 1700000000, OwnedBy: "meta"},
		},
	}
	out := TranslateModelList(in)
	if len(out.Data) != 1 {
		t.Fatalf("data length: %d", len(out.Data))
	}
	m := out.Data[0]
	if m.MaxInputTokens == 0 {
		t.Error("max_input_tokens missing")
	}
	if m.MaxTokens == 0 {
		t.Error("max_tokens missing")
	}
	if m.Capabilities == nil {
		t.Fatal("capabilities missing")
	}
	if m.Capabilities.Thinking == nil || !m.Capabilities.Thinking.Supported {
		t.Errorf("thinking capability missing: %+v", m.Capabilities.Thinking)
	}
	if m.Capabilities.ImageInput == nil || !m.Capabilities.ImageInput.Supported {
		t.Error("image_input capability missing")
	}
}

// ── Tool.Type round-trip ───────────────────────────────────────────────────

func TestAnthropicToolTypeFieldPreservedOnInput(t *testing.T) {
	body := `{
		"model":"m","max_tokens":1,
		"messages":[{"role":"user","content":"hi"}],
		"tools":[{
			"type":"web_search_20250305","name":"web_search",
			"max_uses":3,"allowed_domains":["example.com"]
		}]
	}`
	var req AnthropicRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	if req.Tools[0].Type != "web_search_20250305" {
		t.Errorf("tool.type lost: %q", req.Tools[0].Type)
	}
	if req.Tools[0].MaxUses != 3 {
		t.Errorf("max_uses lost: %d", req.Tools[0].MaxUses)
	}
	if len(req.Tools[0].AllowedDomains) != 1 {
		t.Errorf("allowed_domains lost: %v", req.Tools[0].AllowedDomains)
	}
}

// ── cache_control round-trip ───────────────────────────────────────────────

func TestCacheControlFieldsRoundTrip(t *testing.T) {
	body := `{
		"model":"m","max_tokens":1,
		"system":[{"type":"text","text":"sys","cache_control":{"type":"ephemeral","ttl":"1h"}}],
		"messages":[{"role":"user","content":[
			{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}
		]}],
		"tools":[{"name":"t","input_schema":{},"cache_control":{"type":"ephemeral","ttl":"5m"}}]
	}`
	var req AnthropicRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	if req.Tools[0].CacheControl == nil || req.Tools[0].CacheControl.TTL != "5m" {
		t.Errorf("tool cache_control lost: %+v", req.Tools[0].CacheControl)
	}

	// Re-marshal must keep the cache_control on echo.
	out, _ := json.Marshal(req)
	if !strings.Contains(string(out), `"cache_control":{"type":"ephemeral","ttl":"1h"}`) {
		t.Errorf("system cache_control lost: %s", out)
	}
}

// ── Citation 5종 union round-trip ─────────────────────────────────────────

func TestCitationUnionRoundTrip(t *testing.T) {
	cases := []string{
		`{"type":"char_location","cited_text":"x","document_index":1,"document_title":"D","start_char_index":0,"end_char_index":3}`,
		`{"type":"page_location","cited_text":"x","document_index":1,"document_title":"D","start_page_number":1,"end_page_number":2}`,
		`{"type":"content_block_location","cited_text":"x","document_index":1,"document_title":"D","start_block_index":0,"end_block_index":1}`,
		`{"type":"web_search_result_location","cited_text":"x","url":"https://x","title":"T","encrypted_index":"e"}`,
		`{"type":"search_result_location","cited_text":"x","source":"src","title":"T","search_result_index":0,"start_block_index":0,"end_block_index":1}`,
	}
	for _, src := range cases {
		var c Citation
		if err := json.Unmarshal([]byte(src), &c); err != nil {
			t.Fatalf("unmarshal %q: %v", src, err)
		}
		out, _ := json.Marshal(c)
		// The "type" field must round-trip.
		if !strings.Contains(string(out), `"type":"`+c.Type+`"`) {
			t.Errorf("type lost in roundtrip: %s -> %s", src, out)
		}
	}
}

// ── document block ─────────────────────────────────────────────────────────

func TestDocumentBlockPlainTextInlined(t *testing.T) {
	body := `{
		"model":"m","max_tokens":1,
		"messages":[{"role":"user","content":[
			{"type":"document","source":{"type":"text","content":"INLINE-DOC-TEXT"}}
		]}]
	}`
	var req AnthropicRequest
	_ = json.Unmarshal([]byte(body), &req)
	out, err := TranslateRequest(&req, nil)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(out.Messages)
	if !strings.Contains(string(b), "INLINE-DOC-TEXT") {
		t.Errorf("plain-text document not inlined: %s", b)
	}
}

func TestDocumentBlockPDFFallback(t *testing.T) {
	body := `{
		"model":"m","max_tokens":1,
		"messages":[{"role":"user","content":[
			{"type":"document","title":"my.pdf","source":{"type":"url","url":"https://x/y.pdf"}}
		]}]
	}`
	var req AnthropicRequest
	_ = json.Unmarshal([]byte(body), &req)
	out, _ := TranslateRequest(&req, nil)
	b, _ := json.Marshal(out.Messages)
	if !strings.Contains(string(b), "my.pdf") {
		t.Errorf("pdf title fallback missing: %s", b)
	}
}

// ── search_result block ────────────────────────────────────────────────────

func TestSearchResultBlockFlattenedToText(t *testing.T) {
	body := `{
		"model":"m","max_tokens":1,
		"messages":[{"role":"user","content":[
			{"type":"search_result","title":"T","source":"S","content":[
				{"type":"text","text":"first"},
				{"type":"text","text":"second"}
			]}
		]}]
	}`
	var req AnthropicRequest
	_ = json.Unmarshal([]byte(body), &req)
	out, _ := TranslateRequest(&req, nil)
	b, _ := json.Marshal(out.Messages)
	if !strings.Contains(string(b), "first") || !strings.Contains(string(b), "second") {
		t.Errorf("search_result text not flattened: %s", b)
	}
}

// ── service_tier / container / output_config passthrough ───────────────────

func TestRequestExtensionFieldsRoundTrip(t *testing.T) {
	body := `{
		"model":"m","max_tokens":1,
		"messages":[{"role":"user","content":"hi"}],
		"service_tier":"standard_only",
		"container":"c123",
		"inference_geo":"us",
		"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}},
		"betas":["context-1m-2025-08-07"]
	}`
	var req AnthropicRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	if req.ServiceTier != "standard_only" {
		t.Errorf("service_tier lost: %q", req.ServiceTier)
	}
	if req.Container != "c123" {
		t.Errorf("container lost: %q", req.Container)
	}
	if !strings.Contains(string(req.OutputConfig), "json_schema") {
		t.Errorf("output_config lost: %s", req.OutputConfig)
	}
	if len(req.Betas) != 1 || req.Betas[0] != "context-1m-2025-08-07" {
		t.Errorf("betas lost: %v", req.Betas)
	}
}

// ── thinking adaptive + display ────────────────────────────────────────────

func TestThinkingAdaptiveTriggersChatTemplate(t *testing.T) {
	req := &AnthropicRequest{
		Model:     "m",
		MaxTokens: 1,
		Messages:  []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
		Thinking:  &AnthropicThinkingConfig{Type: "adaptive"},
	}
	out, _ := TranslateRequest(req, nil)
	if len(out.ChatTemplateKwargs) == 0 {
		t.Error("adaptive thinking should set chat_template_kwargs")
	}
}

func TestThinkingDisplayOmittedAccepted(t *testing.T) {
	body := `{
		"model":"m","max_tokens":1,
		"messages":[{"role":"user","content":"hi"}],
		"thinking":{"type":"enabled","budget_tokens":1024,"display":"omitted"}
	}`
	var req AnthropicRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	if req.Thinking.Display != "omitted" {
		t.Errorf("thinking.display lost: %q", req.Thinking.Display)
	}
}

// ── image media_type validation ────────────────────────────────────────────

func TestImageMediaTypeRejectsInvalid(t *testing.T) {
	bad := &ContentSource{Type: "base64", MediaType: "image/svg+xml", Data: "AAAA"}
	if err := validateImageMediaType(bad); err == nil {
		t.Error("expected error for image/svg+xml")
	}
	good := &ContentSource{Type: "base64", MediaType: "image/png", Data: "AAAA"}
	if err := validateImageMediaType(good); err != nil {
		t.Errorf("unexpected error for image/png: %v", err)
	}
	url := &ContentSource{Type: "url", URL: "https://x"}
	if err := validateImageMediaType(url); err != nil {
		t.Errorf("url source should not be validated: %v", err)
	}
}

// ── citations_delta type ──────────────────────────────────────────────────

func TestDeltaBlockCitationsDeltaSerialization(t *testing.T) {
	d := DeltaBlock{
		Type: "citations_delta",
		Citation: &Citation{
			Type: "web_search_result_location",
			URL:  "https://x",
		},
	}
	out, _ := json.Marshal(d)
	if !strings.Contains(string(out), `"type":"citations_delta"`) {
		t.Errorf("type lost: %s", out)
	}
	if !strings.Contains(string(out), `"web_search_result_location"`) {
		t.Errorf("citation payload lost: %s", out)
	}
}

// ── count_tokens response per spec ────────────────────────────────────────

func TestCountTokensResponseOmitsContextManagement(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"count":7}`)) //nolint:errcheck
	}))
	defer upstream.Close()

	srv := NewServer(upstream.URL+"/v1/chat/completions", "")
	body := `{"model":"m","messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest("POST", "/v1/messages/count_tokens", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rr, req)

	if strings.Contains(rr.Body.String(), "context_management") {
		t.Errorf("context_management leaked: %s", rr.Body.String())
	}
	if !strings.Contains(rr.Body.String(), `"input_tokens":7`) {
		t.Errorf("input_tokens missing: %s", rr.Body.String())
	}
}
