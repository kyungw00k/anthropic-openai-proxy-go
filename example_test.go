package proxy_test

import (
	"fmt"
	"net/http"

	proxy "github.com/kyungw00k/anthropic-openai-proxy-go"
)

// Translate mode: Anthropic SDK clients connect to this proxy,
// which translates requests to OpenAI Chat Completions format.
func Example_translateMode() {
	srv := proxy.NewServer(
		"http://localhost:11434/v1/chat/completions", // OpenAI-compatible endpoint (e.g., Ollama, vLLM)
		"your-api-key",
		proxy.WithModelMap(map[string]string{
			"claude-sonnet-4-6":          "llama3.1:70b",
			"claude-haiku-4-5-20251001":  "llama3.1:8b",
		}),
	)

	http.ListenAndServe("127.0.0.1:18900", srv.Handler())
}

// Passthrough mode: forward Anthropic requests unchanged to an upstream Anthropic-compatible endpoint.
func Example_passthroughMode() {
	srv := proxy.NewPassthroughServer(
		"https://api.anthropic.com", // Upstream Anthropic API
		"sk-ant-xxx",
	)

	http.ListenAndServe("127.0.0.1:18900", srv.Handler())
}

// Use with anthropic-sdk-go: point the SDK's base URL to the proxy.
func Example_withAnthropicSDK() {
	// Start proxy in a goroutine
	srv := proxy.NewServer(
		"http://localhost:11434/v1/chat/completions",
		"",
		proxy.WithModelMap(map[string]string{
			"claude-sonnet-4-6": "qwen3-coder-480b-instruct",
		}),
	)
	go http.ListenAndServe("127.0.0.1:18900", srv.Handler())

	// Then use anthropic-sdk-go with the proxy:
	//
	//   import (
	//       "github.com/anthropics/anthropic-sdk-go"
	//       "github.com/anthropics/anthropic-sdk-go/option"
	//   )
	//
	//   client := anthropic.NewClient(
	//       option.WithBaseURL("http://127.0.0.1:18900"),
	//       option.WithAPIKey("proxy-internal"),
	//   )

	fmt.Println("proxy started")
	// Output: proxy started
}
