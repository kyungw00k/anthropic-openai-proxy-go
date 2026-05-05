package proxy

import (
	"strings"
	"testing"
)

// feed runs a sequence of OpenAI SSE lines through TranslateStreamChunk and
// returns the concatenated Anthropic SSE output.
func feed(t *testing.T, model string, lines []string) string {
	t.Helper()
	state := NewStreamState()
	var sb strings.Builder
	for _, l := range lines {
		sb.WriteString(TranslateStreamChunk(l, model, state))
	}
	return sb.String()
}

func TestStreamThinkingEmitsSignatureDelta(t *testing.T) {
	out := feed(t, "claude", []string{
		`data: {"id":"c1","choices":[{"index":0,"delta":{"reasoning_content":"thinking..."},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		`data: [DONE]`,
	})

	checks := []string{
		"event: message_start",
		`"type":"thinking"`,
		`"type":"thinking_delta"`,
		`"thinking":"thinking..."`,
		`"type":"signature_delta"`,
		`"signature":"`,
		"event: content_block_stop",
		`"type":"text"`,
		`"type":"text_delta"`,
		`"text":"hello"`,
		"event: message_delta",
		`"stop_reason":"end_turn"`,
		"event: message_stop",
	}
	for _, c := range checks {
		if !strings.Contains(out, c) {
			t.Errorf("missing %q in stream output:\n%s", c, out)
		}
	}
}

func TestStreamThinkingDeltaUsesThinkingField(t *testing.T) {
	// Regression: previously we put thinking text in `text` field, breaking SDK clients.
	out := feed(t, "claude", []string{
		`data: {"id":"c1","choices":[{"index":0,"delta":{"reasoning_content":"abc"},"finish_reason":""}]}`,
		`data: [DONE]`,
	})
	if !strings.Contains(out, `"type":"thinking_delta"`) {
		t.Fatalf("missing thinking_delta:\n%s", out)
	}
	// The thinking_delta event must NOT carry text:"abc" — it must use thinking:"abc".
	if strings.Contains(out, `"thinking_delta","text":"abc"`) {
		t.Errorf("thinking_delta wrongly used text field:\n%s", out)
	}
	if !strings.Contains(out, `"thinking":"abc"`) {
		t.Errorf("thinking field not populated:\n%s", out)
	}
}

func TestStreamReasoningFieldFallback(t *testing.T) {
	// vLLM uses `reasoning` instead of `reasoning_content`.
	out := feed(t, "claude", []string{
		`data: {"id":"c1","choices":[{"index":0,"delta":{"reasoning":"vllm-think"},"finish_reason":""}]}`,
		`data: [DONE]`,
	})
	if !strings.Contains(out, `"thinking":"vllm-think"`) {
		t.Errorf("reasoning field not picked up:\n%s", out)
	}
}

func TestStreamToolCallEmitsBlocks(t *testing.T) {
	out := feed(t, "claude", []string{
		`data: {"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"calc","arguments":""}}]},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"x\":1}"}}]},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
	})
	for _, c := range []string{
		`"type":"tool_use"`,
		`"name":"calc"`,
		`"type":"input_json_delta"`,
		`"stop_reason":"tool_use"`,
	} {
		if !strings.Contains(out, c) {
			t.Errorf("missing %q in:\n%s", c, out)
		}
	}
}

func TestStreamFinalUsageOnlyChunk(t *testing.T) {
	// Last chunk often has no choices but carries usage.
	out := feed(t, "claude", []string{
		`data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		`data: {"id":"c1","choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3}}`,
		`data: [DONE]`,
	})
	if !strings.Contains(out, `"output_tokens":3`) {
		t.Errorf("output_tokens not populated from final usage chunk:\n%s", out)
	}
	if !strings.Contains(out, `"input_tokens":7`) {
		t.Errorf("input_tokens not propagated:\n%s", out)
	}
}
