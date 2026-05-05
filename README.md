# anthropic-openai-proxy-go

A Go library that proxies [Anthropic Messages API](https://docs.anthropic.com/en/api/messages) requests to OpenAI-compatible endpoints (and vice versa).

Use this with [anthropic-sdk-go](https://github.com/anthropics/anthropic-sdk-go) to connect Anthropic SDK clients to any OpenAI-compatible backend (Ollama, vLLM, LM Studio, etc.).

## Features

- **Translate mode** — Converts Anthropic Messages API ↔ OpenAI Chat Completions format
- **Passthrough mode** — Forwards Anthropic requests unchanged to an upstream endpoint
- **Streaming support** — Full SSE streaming with `signature_delta` for thinking blocks
- **Thinking/Reasoning** — Maps OpenAI `reasoning_content`/`reasoning` ↔ Anthropic `thinking` (with signature)
- **Tool use** — Translates `tool_use`/`tool_result`/`tool_choice` (auto/any/tool/none) between formats
- **Image support** — Both base64 and URL image sources
- **`redacted_thinking`** — Accepted on input (so SDK echo round-trips work)
- **Sampling parameters** — `top_k`, `top_p`, `temperature`, `stop_sequences`, `metadata`
- **Token counting** — `POST /v1/messages/count_tokens` (forwards to upstream `/tokenize` in translate mode)
- **Model listing** — `GET /v1/models` with format translation
- **Model mapping** — Configurable model name translation
- **vLLM extensions** — `kv_transfer_params`, `chat_template_kwargs`, `defer_loading` forwarded transparently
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
| POST | `/v1/messages/count_tokens` | Token counting (forwards to upstream `/tokenize` in translate mode) |
| GET | `/v1/models` | Model list (translated in translate mode, forwarded in passthrough) |
| GET | `/health` | Health check |

## Translation Reference

| Anthropic | OpenAI |
|-----------|--------|
| `thinking` content block (`thinking` + `signature`) | `reasoning_content` / `reasoning` field |
| `redacted_thinking` (input only) | dropped — accepted but not forwarded |
| `tool_use` content block | `tool_calls` array |
| `tool_result` content block (`user` role) | `tool` role message (+ follow-up `user` message for embedded images) |
| `tool_choice: auto` / `any` / `none` / `tool` | `tool_choice: "auto"` / `"required"` / `"none"` / `{type:"function",...}` |
| `image` block (`base64` source) | `image_url` with data URI |
| `image` block (`url` source) | `image_url` with URL |
| `system` (string or blocks, billing header stripped) | `system` role message |
| `top_k`, `metadata`, `kv_transfer_params`, `chat_template_kwargs` | forwarded as-is |
| `stop_reason: "tool_use"` | `finish_reason: "tool_calls"` |
| `stop_reason: "end_turn"` | `finish_reason: "stop"` |
| `stop_reason: "max_tokens"` | `finish_reason: "length"` |
| `signature_delta` SSE event | (synthesized after thinking block ends) |
| `POST /v1/messages/count_tokens` | `POST /v1/tokenize` (vLLM convention) |
| `GET /v1/models` (Anthropic format) | `GET /v1/models` (OpenAI format) |

## License

MIT

Based on [vruru/anthropic-openai-proxy](https://github.com/vruru/anthropic-openai-proxy).
