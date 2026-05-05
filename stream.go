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
	StopReason           string
	StopSequence         string
	TextBuffer           string
	TextBlockStarted     bool
	ReasoningBuffer      string
	ThinkingBlockStarted bool
	ThinkingSignature    string
	HasToolCalls         bool
	ToolArgsReplace      map[int]string
	ToolArgsAppend       map[int]string
	CurrentToolID        string
	CurrentToolIdx       int
}

// NewStreamState creates a new StreamState.
func NewStreamState() *StreamState {
	return &StreamState{
		ToolArgsReplace: make(map[int]string),
		ToolArgsAppend:  make(map[int]string),
		StopReason:      "end_turn",
	}
}

// SSE formats an event as Server-Sent Event.
func SSE(eventType string, dataObj interface{}) string {
	data, _ := json.Marshal(dataObj)
	return fmt.Sprintf("event: %s\ndata: %s\n\n", eventType, string(data))
}

// ResolveArgs chooses the best arguments from dual buffers via JSON validation.
func ResolveArgs(replaceVal, appendVal string) string {
	if replaceVal == "" && appendVal == "" {
		return ""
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
	finalArgs := ResolveArgs(state.ToolArgsReplace[idx], state.ToolArgsAppend[idx])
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

// TranslateStreamChunk converts an OpenAI SSE chunk to Anthropic SSE format.
func TranslateStreamChunk(line, requestModel string, state *StreamState) string {
	if !strings.HasPrefix(line, "data: ") {
		return ""
	}

	data := strings.TrimSpace(line[6:])

	// Handle [DONE]
	if data == "[DONE]" {
		out := ""
		out += closeToolBlock(state)
		out += closeThinkingBlock(state)

		if !state.HasToolCalls {
			if state.TextBlockStarted {
				out += closeTextBlock(state)
			} else if strings.TrimSpace(state.TextBuffer) != "" {
				// Edge case: buffered text never opened a block — open and close now.
				out += SSE("content_block_start", ContentBlockStartEvent{
					Type: "content_block_start", Index: state.BlockIndex,
					ContentBlock: ContentBlock{Type: "text", Text: ""},
				})
				out += SSE("content_block_delta", ContentBlockDeltaEvent{
					Type:  "content_block_delta",
					Index: state.BlockIndex,
					Delta: DeltaBlock{Type: "text_delta", Text: state.TextBuffer},
				})
				out += SSE("content_block_stop", ContentBlockStopEvent{
					Type: "content_block_stop", Index: state.BlockIndex,
				})
				state.BlockIndex++
			}
		}

		var stopSeqPtr *string
		if state.StopSequence != "" {
			s := state.StopSequence
			stopSeqPtr = &s
		}

		out += SSE("message_delta", MessageDeltaEvent{
			Type: "message_delta",
			Delta: MessageDelta{
				StopReason:   state.StopReason,
				StopSequence: stopSeqPtr,
			},
			Usage: MessageDeltaUsage{
				InputTokens:  state.InputTokens,
				OutputTokens: state.OutputTokens,
			},
		})
		out += SSE("message_stop", MessageStopEvent{Type: "message_stop"})
		return out
	}

	// Parse chunk
	var chunk OAIStreamChunk
	if err := json.Unmarshal([]byte(data), &chunk); err != nil {
		return ""
	}

	out := ""

	// Send message_start on the first chunk.
	if !state.Started {
		state.Started = true
		state.BlockIndex = 0
		state.OutputTokens = 0
		state.TextBuffer = ""
		state.HasToolCalls = false
		state.ToolArgsReplace = make(map[int]string)
		state.ToolArgsAppend = make(map[int]string)

		msgID := chunk.ID
		if msgID == "" {
			msgID = fmt.Sprintf("msg_%d", time.Now().UnixNano()/1000000)
		}
		if chunk.Usage != nil {
			state.InputTokens = chunk.Usage.PromptTokens
		}

		out += SSE("message_start", MessageStartEvent{
			Type: "message_start",
			Message: MessageStartEventMessage{
				ID: msgID, Type: "message", Role: "assistant",
				Content: []ContentBlock{}, Model: requestModel,
				Usage: MessageStartUsage{InputTokens: state.InputTokens},
			},
		})
	}

	// Final chunk (usage-only, no choices).
	if len(chunk.Choices) == 0 {
		if chunk.Usage != nil {
			state.InputTokens = chunk.Usage.PromptTokens
			if chunk.Usage.CompletionTokens > 0 {
				state.OutputTokens = chunk.Usage.CompletionTokens
			}
		}
		return out
	}

	delta := chunk.Choices[0].Delta

	// Tool calls.
	if len(delta.ToolCalls) > 0 {
		state.HasToolCalls = true
		state.TextBuffer = ""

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
				state.ToolArgsAppend[tcIdx] = ""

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
				state.ToolArgsAppend[tcIdx] += tc.Function.Arguments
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
		out += SSE("content_block_delta", ContentBlockDeltaEvent{
			Type:  "content_block_delta",
			Index: state.BlockIndex,
			Delta: DeltaBlock{Type: "thinking_delta", Thinking: reasoning},
		})
		state.ReasoningBuffer += reasoning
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
		state.TextBuffer += delta.Content
	}

	// Finish reason and stop sequence.
	if fr := chunk.Choices[0].FinishReason; fr != "" {
		switch fr {
		case "tool_calls", "function_call":
			state.StopReason = "tool_use"
		case "length":
			state.StopReason = "max_tokens"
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

	if chunk.Usage != nil {
		if chunk.Usage.PromptTokens > 0 {
			state.InputTokens = chunk.Usage.PromptTokens
		}
		if chunk.Usage.CompletionTokens > 0 {
			state.OutputTokens = chunk.Usage.CompletionTokens
		}
	}

	return out
}
