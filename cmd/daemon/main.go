package main

import (
	"context"
	"fmt"
	"log"
	"maps"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	proxy "github.com/kyungw00k/anthropic-openai-proxy-go"
)

func main() {
	gatewayURL := os.Getenv("GATEWAY_URL")
	authToken := os.Getenv("ANTHROPIC_AUTH_TOKEN")

	if gatewayURL == "" {
		log.Fatal("GATEWAY_URL is required")
	}

	// No built-in default: with nothing configured, Claude model names are
	// forwarded to the gateway unchanged.
	defaultModel := os.Getenv("ANTHROPIC_DEFAULT_MODEL")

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

	// UPSTREAM_GZIP=off|on|auto — gzip-compress request bodies sent to the
	// gateway. "auto" (default) probes once and transparently falls back to
	// uncompressed on a 400/415 rejection, caching the decision for the
	// process lifetime.
	gzipMode := proxy.GzipRequestAuto
	switch strings.ToLower(os.Getenv("UPSTREAM_GZIP")) {
	case "off", "0", "false":
		gzipMode = proxy.GzipRequestOff
	case "on", "1", "true":
		gzipMode = proxy.GzipRequestOn
	}

	modelMap := map[string]string{
		"claude-sonnet-4-6":          sonnetModel,
		"claude-sonnet-4-5":          sonnetModel,
		"claude-sonnet-4-5-20250514": sonnetModel,
		"claude-opus-4-6":            opusModel,
		"claude-opus-4-5":            opusModel,
		"claude-opus-4-5-20250514":   opusModel,
		"claude-haiku-4-5":           haikuModel,
		"claude-haiku-4-5-20251001":  haikuModel,
	}
	maps.DeleteFunc(modelMap, func(_, upstream string) bool { return upstream == "" })

	srv := proxy.NewServer(gatewayURL, authToken,
		proxy.WithModelMap(modelMap),
		proxy.WithRequestGzip(gzipMode),
		// UPSTREAM_REASONING_EFFORT=1 — forward output_config.effort as reasoning_effort.
		proxy.WithReasoningEffort(os.Getenv("UPSTREAM_REASONING_EFFORT") == "1"),
	)

	httpSrv := &http.Server{
		Addr:              addr,
		Handler:           srv.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
	}

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sigCh
		fmt.Println("\nShutting down proxy...")
		// Shutdown waits for active streams to finish; SSE connections stay
		// non-idle for their duration, so bound the grace period and fall
		// back to a hard close afterwards.
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := httpSrv.Shutdown(ctx); err != nil {
			httpSrv.Close() //nolint:errcheck
		}
	}()

	if err := httpSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("proxy error: %v", err)
	}
}
