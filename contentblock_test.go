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
