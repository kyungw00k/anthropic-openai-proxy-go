package proxy

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

// benchBuildLargeRequest synthesizes a Claude Code-scale Anthropic request:
// a ~24KB system prompt, 15 tools with realistic JSON schemas, and a 40-turn
// conversation mixing text, tool_use, and tool_result blocks.
func benchBuildLargeRequest(withDefs bool) []byte {
	sysText := strings.Repeat("You are a helpful assistant. ", 900) // ~24KB

	mkSchema := func(i int) json.RawMessage {
		if withDefs {
			return json.RawMessage(fmt.Sprintf(`{
				"type":"object",
				"properties":{
					"arg%d":{"$ref":"#/$defs/Item%d"},
					"items":{"type":"array","items":{"$ref":"#/$defs/Item%d"}},
					"verbose":{"type":"boolean"}
				},
				"required":["arg%d"],
				"$defs":{"Item%d":{"type":"object","properties":{"name":{"type":"string"},"count":{"type":"number"},"tags":{"type":"array","items":{"type":"string"}}},"required":["name"]}}
			}`, i, i, i, i, i))
		}
		return json.RawMessage(fmt.Sprintf(`{
			"type":"object",
			"properties":{
				"arg%d":{"type":"string","description":"%s"},
				"items":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"count":{"type":"number"},"tags":{"type":"array","items":{"type":"string"}}}}},
				"verbose":{"type":"boolean"}
			},
			"required":["arg%d"]
		}`, i, strings.Repeat("d", 200), i))
	}

	tools := make([]AnthropicTool, 15)
	for i := range tools {
		tools[i] = AnthropicTool{
			Name:        fmt.Sprintf("tool_%02d", i),
			Description: strings.Repeat("Does something useful. ", 20),
			InputSchema: mkSchema(i),
		}
	}

	type mm struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	msgs := make([]mm, 0, 40)
	msgs = append(msgs, mm{Role: "user", Content: json.RawMessage(`"List the files and analyze the main module"`)})
	for i := range 13 {
		msgs = append(msgs, mm{Role: "assistant", Content: json.RawMessage(fmt.Sprintf(
			`[{"type":"text","text":"I'll run the tool."},{"type":"tool_use","id":"toolu_%03d","name":"tool_%02d","input":{"arg%d":"value-%d"}}]`, i, i%15, i%15, i))})
		msgs = append(msgs, mm{Role: "user", Content: json.RawMessage(fmt.Sprintf(
			`[{"type":"tool_result","tool_use_id":"toolu_%03d","content":[{"type":"text","text":%s}]}]`, i, marshalString(strings.Repeat("line of tool output\n", 80))))})
	}
	msgs = append(msgs, mm{Role: "assistant", Content: json.RawMessage(`[{"type":"text","text":"Analysis complete."}]`)})
	msgs = append(msgs, mm{Role: "user", Content: json.RawMessage(`"Summarize findings"`)})

	sysBlocks := []map[string]any{{"type": "text", "text": sysText}}
	req := map[string]any{
		"model":      "claude-sonnet-4-6",
		"max_tokens": 8192,
		"stream":     true,
		"system":     sysBlocks,
		"tools":      tools,
		"messages":   msgs,
	}
	out, _ := json.Marshal(req)
	return out
}

func marshalString(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

// BenchmarkRequestPipeline measures the full translate-mode request path:
// decode Anthropic JSON → TranslateRequest → encode OpenAI JSON.
func BenchmarkRequestPipeline(b *testing.B) {
	for _, withDefs := range []bool{false, true} {
		name := "no_defs"
		if withDefs {
			name = "with_defs"
		}
		b.Run(name, func(b *testing.B) {
			raw := benchBuildLargeRequest(withDefs)
			b.SetBytes(int64(len(raw)))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				var ar AnthropicRequest
				if err := json.Unmarshal(raw, &ar); err != nil {
					b.Fatal(err)
				}
				oai, err := TranslateRequest(&ar, nil)
				if err != nil {
					b.Fatal(err)
				}
				if _, err := json.Marshal(oai); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkDecodeOnly isolates the initial AnthropicRequest unmarshal.
func BenchmarkDecodeOnly(b *testing.B) {
	raw := benchBuildLargeRequest(false)
	b.SetBytes(int64(len(raw)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		var ar AnthropicRequest
		if err := json.Unmarshal(raw, &ar); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkSanitizeSchema isolates per-tool schema sanitization cost.
func BenchmarkSanitizeSchema(b *testing.B) {
	for _, withDefs := range []bool{false, true} {
		name := "no_defs"
		if withDefs {
			name = "with_defs"
		}
		b.Run(name, func(b *testing.B) {
			raw := benchBuildLargeRequest(withDefs)
			var ar AnthropicRequest
			_ = json.Unmarshal(raw, &ar)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				for _, t := range ar.Tools {
					_ = sanitizeInputSchema(t.InputSchema)
				}
			}
		})
	}
}

// BenchmarkStreamChunk measures per-chunk SSE translation (text deltas,
// reasoning deltas, and tool-call argument fragments).
func BenchmarkStreamChunk(b *testing.B) {
	cases := []struct {
		name string
		line string
	}{
		{"text_delta", `data: {"id":"1","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"content":"Hello, world!"},"finish_reason":null}]}`},
		{"reasoning_delta", `data: {"id":"1","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"thinking hard about"},"finish_reason":null}]}`},
		{"tool_args_delta", `data: {"id":"1","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"","function":{"name":"","arguments":"{\"path\":"}}]},"finish_reason":null}]}`},
		{"usage_final", `data: {"id":"1","object":"chat.completion.chunk","model":"m","choices":[],"usage":{"prompt_tokens":12000,"completion_tokens":340,"prompt_tokens_details":{"cached_tokens":8000}}}`},
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			sink := 0
			for i := 0; i < b.N; i++ {
				st := NewStreamState()
				out := TranslateStreamChunk(tc.line, "req-model", st)
				sink += len(out)
			}
			_ = sink
		})
	}
}

// BenchmarkStreamLongResponse accumulates a ~100KB text response through the
// stream translator to expose quadratic buffer growth, if any.
func BenchmarkStreamLongResponse(b *testing.B) {
	line := `data: {"id":"1","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"content":"0123456789abcdef"},"finish_reason":null}]}`
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		st := NewStreamState()
		sink := 0
		for range 6400 { // 6400 * 16B = ~100KB
			sink += len(TranslateStreamChunk(line, "req-model", st))
		}
		_ = sink
	}
}
