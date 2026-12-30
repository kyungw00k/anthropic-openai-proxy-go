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

// Streamed arguments that form valid JSON but not an object must not reach
// the client as input_json_delta either: the accumulated tool_use.input has
// to be an object, so the block closes with {} instead.
func TestStreamNonObjectToolCallArgs(t *testing.T) {
	out := feed(t, "claude", []string{
		`data: {"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"calc","arguments":""}}]},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"[1,2]"}}]},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
		`data: [DONE]`,
	})
	if strings.Contains(out, `"partial_json":"[1,2]"`) {
		t.Errorf("non-object arguments emitted as input_json_delta:\n%s", out)
	}
	if !strings.Contains(out, `"partial_json":"{}"`) {
		t.Errorf("expected {} input_json_delta fallback:\n%s", out)
	}
}

// H1: content_filter finish_reason maps to refusal stop_reason.
func TestStreamContentFilterMapsToRefusal(t *testing.T) {
	out := feed(t, "claude", []string{
		`data: {"id":"c1","choices":[{"index":0,"delta":{"content":"unsafe"},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"content_filter"}]}`,
		`data: [DONE]`,
	})
	if !strings.Contains(out, `"stop_reason":"refusal"`) {
		t.Errorf("expected stop_reason=refusal in:\n%s", out)
	}
}

// H4: chunk.Model is captured into state.Model and used in message_start.
func TestStreamChunkModelPropagatedToMessageStart(t *testing.T) {
	out := feed(t, "claude-request-name", []string{
		`data: {"id":"c1","model":"served-x","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		`data: [DONE]`,
	})
	if !strings.Contains(out, `"model":"served-x"`) {
		t.Errorf("expected message_start.model=served-x in:\n%s", out)
	}
	if strings.Contains(out, `"model":"claude-request-name"`) {
		t.Errorf("upstream model should override request model when present:\n%s", out)
	}
}

// H4 fallback: when no chunk reports a model, the request model is used.
func TestStreamMessageStartFallsBackToRequestModel(t *testing.T) {
	out := feed(t, "claude-fallback", []string{
		`data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		`data: [DONE]`,
	})
	if !strings.Contains(out, `"model":"claude-fallback"`) {
		t.Errorf("expected fallback to request model in:\n%s", out)
	}
}

// L1: usage.prompt_tokens_details.cached_tokens propagates as cache_read_input_tokens.
func TestStreamCachedTokensInClosingDelta(t *testing.T) {
	out := feed(t, "claude", []string{
		`data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		`data: {"id":"c1","choices":[],"usage":{"prompt_tokens":20,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":10}}}`,
		`data: [DONE]`,
	})
	if !strings.Contains(out, `"cache_read_input_tokens":10`) {
		t.Errorf("expected cache_read_input_tokens=10 in closing message_delta:\n%s", out)
	}
}

// H5: EOF without [DONE] still produces message_delta + message_stop.
// And calling Flush() a second time is a no-op (idempotent).
func TestStreamFlushOnEOFIsIdempotent(t *testing.T) {
	state := NewStreamState()
	var sb strings.Builder
	for _, l := range []string{
		`data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		// note: no [DONE] — simulate upstream EOF
	} {
		sb.WriteString(TranslateStreamChunk(l, "claude", state))
	}

	// Mid-stream output must NOT yet contain the closing events.
	mid := sb.String()
	if strings.Contains(mid, "event: message_delta") {
		t.Errorf("message_delta emitted before Flush:\n%s", mid)
	}

	// Flush emits the close sequence.
	first := state.Flush()
	if !strings.Contains(string(first), "event: message_delta") {
		t.Errorf("Flush did not emit message_delta:\n%s", string(first))
	}
	if !strings.Contains(string(first), "event: message_stop") {
		t.Errorf("Flush did not emit message_stop:\n%s", string(first))
	}

	// Second Flush is a no-op.
	second := state.Flush()
	if len(second) != 0 {
		t.Errorf("second Flush should be empty, got %d bytes: %s", len(second), string(second))
	}
}

// H5: when [DONE] arrives normally, calling Flush() afterward is also a no-op.
func TestStreamFlushAfterDoneIsNoOp(t *testing.T) {
	state := NewStreamState()
	for _, l := range []string{
		`data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":""}]}`,
		`data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		`data: [DONE]`,
	} {
		_ = TranslateStreamChunk(l, "claude", state)
	}
	tail := state.Flush()
	if len(tail) != 0 {
		t.Errorf("Flush after [DONE] should be empty, got: %s", string(tail))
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
