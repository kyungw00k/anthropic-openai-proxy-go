# anthropic-openai-proxy-go

A Go library that proxies [Anthropic Messages API](https://docs.anthropic.com/en/api/messages) requests to OpenAI-compatible endpoints (and vice versa).

Use this with [anthropic-sdk-go](https://github.com/anthropics/anthropic-sdk-go) to connect Anthropic SDK clients to any OpenAI-compatible backend (Ollama, vLLM, LM Studio, etc.).

## Features

- **Translate mode** — Converts Anthropic Messages API ↔ OpenAI Chat Completions format
- **Passthrough mode** — Forwards Anthropic requests unchanged to an upstream endpoint
- **Streaming support** — Full SSE streaming translation with state machine
- **Thinking/Reasoning** — Maps OpenAI `reasoning_content` to Anthropic `thinking` blocks
- **Tool use** — Translates tool_use/tool_result between formats
- **Image support** — Base64 image content block translation
- **Model listing** — `GET /v1/models` with format translation
- **Model mapping** — Configurable model name translation
- **Zero dependencies** — Standard library only

## Install

```bash
go get github.com/kyungw00k/anthropic-openai-proxy-go
```

## Usage

### Translate Mode

Route Anthropic SDK requests to an OpenAI-compatible backend:

```go
package main

import (
    "net/http"

    proxy "github.com/kyungw00k/anthropic-openai-proxy-go"
)

func main() {
    srv := proxy.NewServer(
        "http://localhost:11434/v1/chat/completions", // Ollama, vLLM, etc.
        "your-api-key",
        proxy.WithModelMap(map[string]string{
            "claude-sonnet-4-6":          "llama3.1:70b",
            "claude-haiku-4-5-20251001":  "llama3.1:8b",
        }),
    )

    http.ListenAndServe(":18900", srv.Handler())
}
```

### Passthrough Mode

Forward Anthropic requests to another Anthropic-compatible endpoint:

```go
srv := proxy.NewPassthroughServer(
    "https://api.anthropic.com",
    "sk-ant-xxx",
)
http.ListenAndServe(":18900", srv.Handler())
```

### With anthropic-sdk-go

Point the SDK's base URL to the proxy:

```go
import (
    "github.com/anthropics/anthropic-sdk-go"
    "github.com/anthropics/anthropic-sdk-go/option"
)

client := anthropic.NewClient(
    option.WithBaseURL("http://127.0.0.1:18900"),
    option.WithAPIKey("any-key"),
)
```

This lets you use the full Anthropic SDK (messages, streaming, tool use) against any OpenAI-compatible backend.

## API

### Server

```go
// Translate mode: Anthropic → OpenAI
proxy.NewServer(gatewayURL, gatewayKey string, opts ...Option) *Server

// Passthrough mode: Anthropic → Anthropic
proxy.NewPassthroughServer(baseURL, authToken string, opts ...Option) *Server
```

### Options

| Option | Description |
|--------|-------------|
| `WithModelMap(map[string]string)` | Custom model name mapping |
| `WithHTTPClient(*http.Client)` | Custom HTTP client for upstream requests |

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/messages` | Proxy handler |
| GET | `/v1/models` | Model list (translated in translate mode, forwarded in passthrough) |
| GET | `/health` | Health check |

## Translation Reference

| Anthropic | OpenAI |
|-----------|--------|
| `thinking` content block | `reasoning_content` field |
| `tool_use` content block | `tool_calls` array |
| `tool_result` content block | `tool` role message |
| `image` content block | `image_url` content |
| `system` (string or blocks) | `system` role message |
| `stop_reason: "tool_use"` | `finish_reason: "tool_calls"` |
| `stop_reason: "end_turn"` | `finish_reason: "stop"` |
| `stop_reason: "max_tokens"` | `finish_reason: "length"` |
| `GET /v1/models` (Anthropic format) | `GET /v1/models` (OpenAI format) |

## License

MIT

Based on [vruru/anthropic-openai-proxy](https://github.com/vruru/anthropic-openai-proxy).
