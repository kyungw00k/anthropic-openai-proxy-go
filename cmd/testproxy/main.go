package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"time"

	proxy "github.com/kyungw00k/anthropic-openai-proxy-go"
)

func main() {
	mode := os.Getenv("PROXY_MODE") // "translate" or "passthrough" (default)
	gatewayURL := os.Getenv("GATEWAY_URL")
	authToken := os.Getenv("ANTHROPIC_AUTH_TOKEN")
	model := os.Getenv("ANTHROPIC_DEFAULT_SONNET_MODEL")

	if gatewayURL == "" || authToken == "" {
		fmt.Fprintln(os.Stderr, "GATEWAY_URL and ANTHROPIC_AUTH_TOKEN required")
		os.Exit(1)
	}
	if model == "" {
		model = "claude-sonnet-4-6"
	}

	// Start proxy
	var srv *proxy.Server
	switch mode {
	case "translate":
		srv = proxy.NewServer(gatewayURL, authToken, proxy.WithModelMap(map[string]string{
			"claude-sonnet-4-6": model,
		}))
		fmt.Printf("Proxy mode: translate (Anthropic → OpenAI)\n")
		fmt.Printf("Gateway: %s\n", gatewayURL)
		fmt.Printf("Model mapping: claude-sonnet-4-6 → %s\n\n", model)
		model = "claude-sonnet-4-6" // client sends Anthropic model name
	default:
		srv = proxy.NewPassthroughServer(gatewayURL, authToken)
		fmt.Printf("Proxy mode: passthrough (Anthropic → Anthropic)\n")
		fmt.Printf("Gateway: %s\n", gatewayURL)
		fmt.Printf("Model: %s\n\n", model)
	}

	addr := "127.0.0.1:18900"
	go func() {
		if err := http.ListenAndServe(addr, srv.Handler()); err != nil {
			fmt.Fprintf(os.Stderr, "proxy error: %v\n", err)
		}
	}()
	time.Sleep(100 * time.Millisecond)

	// Test 1: Non-streaming (max_tokens=1024 to let reasoning finish)
	fmt.Println("=== Non-streaming test (max_tokens=1024) ===")
	reqBody, _ := json.Marshal(map[string]interface{}{
		"model":      model,
		"max_tokens": 1024,
		"messages":   []map[string]string{{"role": "user", "content": "Say hello in Korean, one sentence only."}},
	})

	resp, err := http.Post("http://"+addr+"/v1/messages", "application/json", bytes.NewReader(reqBody))
	if err != nil {
		fmt.Fprintf(os.Stderr, "request error: %v\n", err)
		os.Exit(1)
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)
	fmt.Printf("Status: %d\n", resp.StatusCode)

	var pretty bytes.Buffer
	if json.Indent(&pretty, body, "", "  ") == nil {
		fmt.Println(pretty.String())
	} else {
		fmt.Println(string(body))
	}

	// Test 2: Streaming (max_tokens=1024)
	fmt.Println("\n=== Streaming test (max_tokens=1024) ===")
	reqBody2, _ := json.Marshal(map[string]interface{}{
		"model":      model,
		"max_tokens": 1024,
		"stream":     true,
		"messages":   []map[string]string{{"role": "user", "content": "Count 1 to 5 in Korean."}},
	})

	resp2, err := http.Post("http://"+addr+"/v1/messages", "application/json", bytes.NewReader(reqBody2))
	if err != nil {
		fmt.Fprintf(os.Stderr, "stream request error: %v\n", err)
		os.Exit(1)
	}
	defer resp2.Body.Close()

	fmt.Printf("Status: %d\n", resp2.StatusCode)
	streamBody, _ := io.ReadAll(resp2.Body)
	fmt.Println(string(streamBody))

	// Test 3: Model list
	fmt.Println("\n=== Model list test ===")
	resp3, err := http.Get("http://" + addr + "/v1/models")
	if err != nil {
		fmt.Fprintf(os.Stderr, "models request error: %v\n", err)
		os.Exit(1)
	}
	defer resp3.Body.Close()

	modelsBody, _ := io.ReadAll(resp3.Body)
	fmt.Printf("Status: %d\n", resp3.StatusCode)

	var prettyModels bytes.Buffer
	if json.Indent(&prettyModels, modelsBody, "", "  ") == nil {
		fmt.Println(prettyModels.String())
	} else {
		fmt.Println(string(modelsBody))
	}
}
