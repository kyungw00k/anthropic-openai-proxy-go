package proxy

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestContentBlockEmptyTextPreserved(t *testing.T) {
	b := ContentBlock{Type: "text"}
	out, err := json.Marshal(b)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"text":""`) {
		t.Errorf("empty text field should be preserved on text blocks: %s", out)
	}
}

func TestContentBlockEmptyThinkingPreserved(t *testing.T) {
	b := ContentBlock{Type: "thinking"}
	out, err := json.Marshal(b)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"thinking":""`) {
		t.Errorf("empty thinking field should be preserved on thinking blocks: %s", out)
	}
}

func TestContentBlockNonTextDoesNotInjectEmptyText(t *testing.T) {
	b := ContentBlock{Type: "tool_use", ID: "x", Name: "calc"}
	out, _ := json.Marshal(b)
	if strings.Contains(string(out), `"text":""`) {
		t.Errorf("tool_use should not inject empty text: %s", out)
	}
	if strings.Contains(string(out), `"thinking":""`) {
		t.Errorf("tool_use should not inject empty thinking: %s", out)
	}
}

func TestContentBlockTextWithValuePreserved(t *testing.T) {
	b := ContentBlock{Type: "text", Text: "hello"}
	out, _ := json.Marshal(b)
	if !strings.Contains(string(out), `"text":"hello"`) {
		t.Errorf("text value lost: %s", out)
	}
}

// M8: cache_control: {type:"ephemeral", ttl:"5m"|"1h"} must survive JSON
// round-trips on every block type that Anthropic accepts breakpoints on.
// We do not act on cache_control when targeting an OpenAI-compatible
// upstream (it is a no-op there), but we MUST preserve it on the input
// data path so passthrough mode and request echoing keep the breakpoint.
func TestContentBlockCacheControlRoundTrip(t *testing.T) {
	cases := []struct {
		name string
		raw  string
	}{
		{
			"text",
			`{"type":"text","text":"x","cache_control":{"type":"ephemeral","ttl":"5m"}}`,
		},
		{
			"image_base64",
			`{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAA"},"cache_control":{"type":"ephemeral","ttl":"1h"}}`,
		},
		{
			"document_url",
			`{"type":"document","source":{"type":"url","url":"https://x.pdf"},"title":"t","cache_control":{"type":"ephemeral","ttl":"1h"}}`,
		},
		{
			"tool_use",
			`{"type":"tool_use","id":"id","name":"calc","input":{},"cache_control":{"type":"ephemeral","ttl":"5m"}}`,
		},
		{
			"tool_result",
			`{"type":"tool_result","tool_use_id":"id","content":"ok","cache_control":{"type":"ephemeral","ttl":"5m"}}`,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var b ContentBlock
			if err := json.Unmarshal([]byte(c.raw), &b); err != nil {
				t.Fatalf("unmarshal: %v", err)
			}
			if b.CacheControl == nil {
				t.Fatalf("cache_control not parsed: %+v", b)
			}
			out, err := json.Marshal(b)
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			if !strings.Contains(string(out), `"cache_control"`) {
				t.Errorf("cache_control lost on re-marshal: %s", out)
			}
			if !strings.Contains(string(out), `"ttl"`) {
				t.Errorf("ttl lost on re-marshal: %s", out)
			}
		})
	}
}

// AnthropicTool also takes cache_control breakpoints on the definition
// itself; verify it round-trips so passthrough mode does not lose them.
func TestAnthropicToolCacheControlRoundTrip(t *testing.T) {
	raw := `{"name":"save","input_schema":{},"cache_control":{"type":"ephemeral","ttl":"1h"}}`
	var tool AnthropicTool
	if err := json.Unmarshal([]byte(raw), &tool); err != nil {
		t.Fatal(err)
	}
	if tool.CacheControl == nil || tool.CacheControl.TTL != "1h" {
		t.Fatalf("tool cache_control not parsed: %+v", tool.CacheControl)
	}
	out, _ := json.Marshal(tool)
	if !strings.Contains(string(out), `"cache_control"`) || !strings.Contains(string(out), `"1h"`) {
		t.Errorf("tool cache_control lost on re-marshal: %s", out)
	}
}

func TestContentBlockCitationsRoundTrip(t *testing.T) {
	src := `{
		"type":"text","text":"x",
		"citations":[{"type":"web_search_result_location","url":"https://x","title":"X"}]
	}`
	var b ContentBlock
	if err := json.Unmarshal([]byte(src), &b); err != nil {
		t.Fatal(err)
	}
	if len(b.Citations) != 1 || b.Citations[0].URL != "https://x" {
		t.Errorf("citations not parsed: %+v", b.Citations)
	}
	out, _ := json.Marshal(b)
	if !strings.Contains(string(out), "web_search_result_location") {
		t.Errorf("citation lost on re-marshal: %s", out)
	}
}
