package main

import (
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"

	proxy "github.com/kyungw00k/anthropic-openai-proxy-go"
)

func main() {
	gatewayURL := os.Getenv("GATEWAY_URL")
	authToken := os.Getenv("ANTHROPIC_AUTH_TOKEN")

	if gatewayURL == "" {
		log.Fatal("GATEWAY_URL is required")
	}

	defaultModel := os.Getenv("ANTHROPIC_DEFAULT_MODEL")
	if defaultModel == "" {
		defaultModel = "glm-5-fp8"
	}

	sonnetModel := os.Getenv("ANTHROPIC_DEFAULT_SONNET_MODEL")
	if sonnetModel == "" {
		sonnetModel = defaultModel
	}

	opusModel := os.Getenv("ANTHROPIC_DEFAULT_OPUS_MODEL")
	if opusModel == "" {
		opusModel = defaultModel
	}

	haikuModel := os.Getenv("ANTHROPIC_DEFAULT_HAIKU_MODEL")
	if haikuModel == "" {
		haikuModel = defaultModel
	}

	addr := os.Getenv("PROXY_ADDR")
	if addr == "" {
		addr = "127.0.0.1:18900"
	}

	srv := proxy.NewServer(gatewayURL, authToken, proxy.WithModelMap(map[string]string{
		"claude-sonnet-4-6":        sonnetModel,
		"claude-sonnet-4-5":        sonnetModel,
		"claude-sonnet-4-5-20250514": sonnetModel,
		"claude-opus-4-6":          opusModel,
		"claude-opus-4-5":          opusModel,
		"claude-opus-4-5-20250514":  opusModel,
		"claude-haiku-4-5":         haikuModel,
		"claude-haiku-4-5-20251001": haikuModel,
	}))

	fmt.Printf("Proxy: translate (Anthropic -> OpenAI)\n")
	fmt.Printf("Gateway: %s\n", gatewayURL)
	fmt.Printf("Listen:  %s\n", addr)
	fmt.Printf("Models:  sonnet=%s, opus=%s, haiku=%s\n\n", sonnetModel, opusModel, haikuModel)

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	go func() {
		<-sigCh
		fmt.Println("\nShutting down proxy...")
		os.Exit(0)
	}()

	if err := http.ListenAndServe(addr, srv.Handler()); err != nil {
		log.Fatalf("proxy error: %v", err)
	}
}
