package proxy

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

// StreamState maintains state during streaming translation.
type StreamState struct {
	Started              bool
	BlockIndex           int
	ToolBlockStarted     bool
	OutputTokens         int
	InputTokens          int
	CachedTokens         int
	StopReason           string
	StopSequence         string
	TextBlockStarted     bool
	ThinkingBlockStarted bool
	ThinkingSignature    string
	HasToolCalls         bool
	ToolArgsReplace      map[int]string
	// ToolArgsAppend accumulates streamed tool-call argument fragments
	// incrementally. strings.Builder keeps a long tool-call stream O(n)
	// in both copies and allocations; a plain string concat here would be
	// quadratic over the argument length.
	ToolArgsAppend map[int]*strings.Builder
	CurrentToolID  string
	CurrentToolIdx int
	// OmitThinking suppresses thinking_delta text (request thinking.display
	// "omitted"); the block still opens and closes with its signature.
	OmitThinking bool
	// Model is the model name reported by upstream chunks. Captured on the
	// first chunk that has it; falls back to the request model if upstream
	// never reports one. We use pattern (b): message_start is emitted with
	// requestModel (preserving current emission timing/latency); state.Model
	// is then maintained for any later events that may carry model info.
	Model string
	// closingEmitted is set after Flush() emits the closing events
	// (message_delta + message_stop). It guarantees idempotency so that
	// both the [DONE] path and an EOF/abort path converge on a single emit.
	closingEmitted bool
}

// NewStreamState creates a new StreamState.
func NewStreamState() *StreamState {
	return &StreamState{
		ToolArgsReplace: make(map[int]string),
		ToolArgsAppend:  make(map[int]*strings.Builder),
		StopReason:      "end_turn",
	}
}

// SSE formats an event as Server-Sent Event.
func SSE(eventType string, dataObj interface{}) string {
	data, _ := json.Marshal(dataObj)
	return "event: " + eventType + "\ndata: " + string(data) + "\n\n"
}

// ResolveArgs chooses the best arguments from dual buffers via JSON
// validation. A buffer holding a JSON object wins over one holding any
// other JSON value, because the accumulated Anthropic tool_use.input
// must be an object.
func ResolveArgs(replaceVal, appendVal string) string {
	if replaceVal == "" && appendVal == "" {
		return ""
	}
	if isJSONObject(replaceVal) {
		return replaceVal
	}
	if isJSONObject(appendVal) {
		return appendVal
	}
	if replaceVal != "" {
		var test interface{}
		if err := json.Unmarshal([]byte(replaceVal), &test); err == nil {
			return replaceVal
		}
	}
	if appendVal != "" {
		var test interface{}
		if err := json.Unmarshal([]byte(appendVal), &test); err == nil {
			return appendVal
		}
	}
	if replaceVal != "" {
		return replaceVal
	}
	return appendVal
}

// closeThinkingBlock emits the trailing signature_delta + content_block_stop
// for an open thinking block.
func closeThinkingBlock(state *StreamState) string {
	if !state.ThinkingBlockStarted {
		return ""
	}
	out := ""
	if state.ThinkingSignature != "" {
		out += SSE("content_block_delta", ContentBlockDeltaEvent{
			Type:  "content_block_delta",
			Index: state.BlockIndex,
			Delta: DeltaBlock{Type: "signature_delta", Signature: state.ThinkingSignature},
		})
	}
	out += SSE("content_block_stop", ContentBlockStopEvent{
		Type: "content_block_stop", Index: state.BlockIndex,
	})
	state.BlockIndex++
	state.ThinkingBlockStarted = false
	state.ThinkingSignature = ""
	return out
}

// closeTextBlock emits content_block_stop for an open text block.
func closeTextBlock(state *StreamState) string {
	if !state.TextBlockStarted {
		return ""
	}
	out := SSE("content_block_stop", ContentBlockStopEvent{
		Type: "content_block_stop", Index: state.BlockIndex,
	})
	state.BlockIndex++
	state.TextBlockStarted = false
	return out
}

// closeToolBlock flushes accumulated arguments and emits content_block_stop.
func closeToolBlock(state *StreamState) string {
	if !state.ToolBlockStarted {
		return ""
	}
	out := ""
	idx := state.CurrentToolIdx
	appendVal := ""
	if b := state.ToolArgsAppend[idx]; b != nil {
		appendVal = b.String()
	}
	finalArgs := ResolveArgs(state.ToolArgsReplace[idx], appendVal)
	if len(finalArgs) > 0 && !isJSONObject(finalArgs) {
		// Malformed or non-object arguments would leave the client with a
		// tool_use.input that is not an object; close with {} instead,
		// matching the non-streaming fallback in TranslateResponse.
		finalArgs = "{}"
	}
	if len(finalArgs) > 0 {
		out += SSE("content_block_delta", ContentBlockDeltaEvent{
			Type:  "content_block_delta",
			Index: state.BlockIndex,
			Delta: DeltaBlock{Type: "input_json_delta", PartialJSON: finalArgs},
		})
	}
	out += SSE("content_block_stop", ContentBlockStopEvent{
		Type: "content_block_stop", Index: state.BlockIndex,
	})
	state.BlockIndex++
	state.ToolBlockStarted = false
	return out
}

// Flush emits the closing event sequence (any open content_block_stop, then
// message_delta, then message_stop) and is IDEMPOTENT — calling it more than
// once returns an empty slice. Both the normal [DONE] path and the
// EOF/abort path go through this single helper so the close sequence is
// emitted in exactly one place.
func (s *StreamState) Flush() []byte {
	if s.closingEmitted {
		return nil
	}
	s.closingEmitted = true

	out := ""
	out += closeToolBlock(s)
	out += closeThinkingBlock(s)
	out += closeTextBlock(s)

	var stopSeqPtr *string
	if s.StopSequence != "" {
		v := s.StopSequence
		stopSeqPtr = &v
	}

	usage := MessageDeltaUsage{
		InputTokens:  s.InputTokens,
		OutputTokens: s.OutputTokens,
	}
	if s.CachedTokens > 0 {
		ct := s.CachedTokens
		usage.CacheReadInputTokens = &ct
	}

	out += SSE("message_delta", MessageDeltaEvent{
		Type: "message_delta",
		Delta: MessageDelta{
			StopReason:   s.StopReason,
			StopSequence: stopSeqPtr,
		},
		Usage: usage,
	})
	out += SSE("message_stop", MessageStopEvent{Type: "message_stop"})
	return []byte(out)
}

// recordUsage folds a chunk's usage into the state, ignoring zero counts so a
// later sparse chunk cannot erase earlier totals.
func (s *StreamState) recordUsage(u *OAIUsage) {
	if u == nil {
		return
	}
	if u.PromptTokens > 0 {
		input, cached := u.split()
		s.InputTokens = input
		if cached > 0 {
			s.CachedTokens = cached
		}
	}
	if u.CompletionTokens > 0 {
		s.OutputTokens = u.CompletionTokens
	}
}

// TranslateStreamChunk converts an OpenAI SSE chunk to Anthropic SSE format.
func TranslateStreamChunk(line, requestModel string, state *StreamState) string {
	if !strings.HasPrefix(line, "data: ") {
		return ""
	}

	data := strings.TrimSpace(line[6:])

	// Handle [DONE] — delegate to Flush() so the close sequence is emitted
	// in exactly one place (idempotent across [DONE] and EOF paths).
	if data == "[DONE]" {
		return string(state.Flush())
	}

	// Parse chunk
	var chunk OAIStreamChunk
	if err := json.Unmarshal([]byte(data), &chunk); err != nil {
		return ""
	}

	out := ""

	// Capture upstream model name when present (H4). Pattern (b): we keep
	// message_start emission on the first chunk (not deferred) so latency
	// behaviour is unchanged. state.Model is the source of truth thereafter
	// — it is initialized to requestModel and overwritten by any chunk that
	// carries a non-empty Model.
	if chunk.Model != "" {
		state.Model = chunk.Model
	}

	// Send message_start on the first chunk.
	if !state.Started {
		state.Started = true
		state.BlockIndex = 0
		state.OutputTokens = 0
		state.HasToolCalls = false
		state.ToolArgsReplace = make(map[int]string)
		state.ToolArgsAppend = make(map[int]*strings.Builder)

		msgID := chunk.ID
		if msgID == "" {
			msgID = fmt.Sprintf("msg_%d", time.Now().UnixNano()/1000000)
		}
		startUsage := MessageStartUsage{}
		if chunk.Usage != nil {
			state.InputTokens, state.CachedTokens = chunk.Usage.split()
			startUsage.InputTokens = state.InputTokens
			if state.CachedTokens > 0 {
				ct := state.CachedTokens
				startUsage.CacheReadInputTokens = &ct
			}
		}

		// Use upstream-reported model when available, else the request model.
		emitModel := state.Model
		if emitModel == "" {
			emitModel = requestModel
			state.Model = requestModel
		}

		out += SSE("message_start", MessageStartEvent{
			Type: "message_start",
			Message: MessageStartEventMessage{
				ID: msgID, Type: "message", Role: "assistant",
				Content: []ContentBlock{}, Model: emitModel,
				Usage: startUsage,
			},
		})
	}

	// Final chunk (usage-only, no choices).
	if len(chunk.Choices) == 0 {
		state.recordUsage(chunk.Usage)
		return out
	}

	delta := chunk.Choices[0].Delta

	// Tool calls.
	if len(delta.ToolCalls) > 0 {
		state.HasToolCalls = true

		// Close text/thinking blocks before opening a tool block.
		if state.TextBlockStarted {
			out += closeTextBlock(state)
		}
		if state.ThinkingBlockStarted {
			out += closeThinkingBlock(state)
		}

		for _, tc := range delta.ToolCalls {
			tcIdx := tc.Index
			if tcIdx == 0 && tc.ID == "" && tc.Function.Name == "" {
				tcIdx = state.CurrentToolIdx
			}

			if tc.Function.Name != "" {
				out += closeToolBlock(state)

				toolID := tc.ID
				if toolID == "" {
					toolID = fmt.Sprintf("toolu_%d", time.Now().UnixNano()/1000000)
				}

				state.CurrentToolID = toolID
				state.CurrentToolIdx = tcIdx
				state.StopReason = "tool_use"
				state.ToolBlockStarted = true
				state.ToolArgsReplace[tcIdx] = ""
				state.ToolArgsAppend[tcIdx] = &strings.Builder{}

				out += SSE("content_block_start", ContentBlockStartEvent{
					Type: "content_block_start", Index: state.BlockIndex,
					ContentBlock: ContentBlock{
						Type: "tool_use", ID: state.CurrentToolID,
						Name: tc.Function.Name, Input: json.RawMessage("{}"),
					},
				})
			}

			if tc.Function.Arguments != "" {
				state.ToolArgsReplace[tcIdx] = tc.Function.Arguments
				b := state.ToolArgsAppend[tcIdx]
				if b == nil {
					b = &strings.Builder{}
					state.ToolArgsAppend[tcIdx] = b
				}
				b.WriteString(tc.Function.Arguments)
			}
		}
	}

	// Reasoning (thinking) deltas.
	if reasoning := delta.ReasoningText(); reasoning != "" {
		if !state.ThinkingBlockStarted {
			// Close any other open block first.
			if state.TextBlockStarted {
				out += closeTextBlock(state)
			}
			if state.ToolBlockStarted {
				out += closeToolBlock(state)
			}
			state.ThinkingBlockStarted = true
			state.ThinkingSignature = newSignature()
			out += SSE("content_block_start", ContentBlockStartEvent{
				Type: "content_block_start", Index: state.BlockIndex,
				ContentBlock: ContentBlock{Type: "thinking", Thinking: ""},
			})
		}
		if !state.OmitThinking {
			out += SSE("content_block_delta", ContentBlockDeltaEvent{
				Type:  "content_block_delta",
				Index: state.BlockIndex,
				Delta: DeltaBlock{Type: "thinking_delta", Thinking: reasoning},
			})
		}
	}

	// Text content deltas.
	if delta.Content != "" {
		if state.ThinkingBlockStarted {
			out += closeThinkingBlock(state)
		}
		if state.ToolBlockStarted {
			out += closeToolBlock(state)
		}
		if !state.TextBlockStarted {
			state.TextBlockStarted = true
			out += SSE("content_block_start", ContentBlockStartEvent{
				Type: "content_block_start", Index: state.BlockIndex,
				ContentBlock: ContentBlock{Type: "text", Text: ""},
			})
		}
		out += SSE("content_block_delta", ContentBlockDeltaEvent{
			Type:  "content_block_delta",
			Index: state.BlockIndex,
			Delta: DeltaBlock{Type: "text_delta", Text: delta.Content},
		})
	}

	// Finish reason and stop sequence.
	if fr := chunk.Choices[0].FinishReason; fr != "" {
		switch fr {
		case "tool_calls", "function_call":
			state.StopReason = "tool_use"
		case "length":
			state.StopReason = "max_tokens"
		case "content_filter":
			// H1: OpenAI's content_filter maps to Anthropic's refusal stop reason.
			state.StopReason = "refusal"
		case "stop":
			switch {
			case state.HasToolCalls:
				state.StopReason = "tool_use"
			case chunk.Choices[0].StopReason != "":
				state.StopReason = "stop_sequence"
				state.StopSequence = chunk.Choices[0].StopReason
			default:
				state.StopReason = "end_turn"
			}
		default:
			if state.HasToolCalls {
				state.StopReason = "tool_use"
			}
		}
	}

	state.recordUsage(chunk.Usage)

	return out
}
