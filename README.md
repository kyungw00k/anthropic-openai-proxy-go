# anthropic-openai-proxy-go

A Go library that proxies [Anthropic Messages API](https://docs.anthropic.com/en/api/messages) requests to OpenAI-compatible endpoints (and vice versa).

Use this with [anthropic-sdk-go](https://github.com/anthropics/anthropic-sdk-go) to connect Anthropic SDK clients to any OpenAI-compatible backend (Ollama, vLLM, LM Studio, etc.).

## Features

- **Translate mode** — Converts Anthropic Messages API ↔ OpenAI Chat Completions format
- **Passthrough mode** — Forwards Anthropic requests unchanged to an upstream endpoint
- **Streaming support** — Full SSE streaming with `signature_delta` for thinking blocks; multi-line `data:` field concatenation per the SSE spec; comment-line keep-alives ignored; idempotent close-event flush on EOF/abort so SDK clients never hang when the upstream disconnects without `[DONE]`
- **Spec-correct errors** — HTTP-status-driven `error.type` mapping (`invalid_request_error`, `authentication_error`, `billing_error`, `permission_error`, `not_found_error`, `request_too_large`, `rate_limit_error`, `timeout_error`, `overloaded_error`, `api_error`) with `request_id`
- **Stop-reason coverage** — `tool_calls`/`function_call` → `tool_use`, `length` → `max_tokens`, `content_filter` → `refusal`, vLLM matched-stop → `stop_sequence`
- **SDK-safe content blocks** — empty `text:""` / `thinking:""` preserved on `content_block_start`
- **Thinking/Reasoning** — `reasoning_content`/`reasoning` ↔ `thinking` (with signature); `thinking.type` `enabled`/`adaptive` merges into `chat_template_kwargs`; `thinking.display: "omitted"` preserved
- **Tool use** — `tool_use`, `tool_result` (with `is_error: true` preserved as a `[tool_error]` prefix on the OpenAI side, which has no native error flag), `tool_choice` (auto/any/tool/none + OpenAI-style `function` alias + `disable_parallel_tool_use`); malformed streamed tool-call arguments fall back to `{}` instead of fabricating a `{"raw": …}` parameter; `Tool.type` (custom/bash/code_execution/web_search/web_fetch/text_editor/memory/tool_search) preserved with all server-tool fields (`max_uses`, `allowed_domains`, `max_content_tokens`, …); GLM-5.2's `tool_stream: true` (opt-in via `WithToolStream`) so streamed tool-call arguments arrive as standard `delta.tool_calls` fragments
- **Tool input schemas** — `$ref` / `$defs` / `definitions` automatically inlined and stripped before being sent upstream so vLLM-grammar / Outlines / Ollama structured-output backends honor SDK-generated schemas; circular references and external `$ref`s are left intact
- **Prompt caching** — `cache_control: {type:"ephemeral", ttl:"5m"\|"1h"}` accepted on text/image/document/tool_use/tool_result/system blocks and tool definitions; `usage.prompt_tokens_details.cached_tokens` from the upstream surfaces as Anthropic `cache_read_input_tokens` on both the non-stream response and the closing `message_delta`
- **Upstream model passthrough** — non-stream responses and the streamed `message_start` reflect the model name reported by the upstream (falling back to the request model when omitted), preserving billing/audit signals
- **Image support** — both base64 (with media_type validation) and URL image sources
- **Document blocks** — PDF/text/content sources accepted; plain-text inlined for OpenAI upstreams
- **Search result blocks** — `search_result` content flattened to text
- **Echo round-trips** — `redacted_thinking`, `server_tool_use`, `web_search_tool_result`, all 5 citation location types (`char_location`, `page_location`, `content_block_location`, `web_search_result_location`, `search_result_location`), `citations_delta`
- **Spec-compliant model list** — `GET /v1/models` returns `id`, `display_name`, `created_at`, `max_input_tokens`, `max_tokens`, and full `capabilities` object
- **Sampling parameters** — `top_k`, `top_p`, `temperature`, `stop_sequences`, `metadata`, vLLM matched-stop → `stop_sequence`
- **Request extensions preserved** — `service_tier`, `container`, `inference_geo`, `output_config`, `mcp_servers`, `context_management`, `betas`
- **Token counting** — `POST /v1/messages/count_tokens` (spec-compliant `{input_tokens}` response in translate mode; forwards to upstream `/tokenize`)
- **Model mapping** — configurable model name translation
- **vLLM extensions** — `kv_transfer_params`, `chat_template_kwargs`, `defer_loading` forwarded transparently
- **Mid-stream errors** — fatal upstream errors emit `event: error` instead of silently dropping
- **Zero dependencies** — standard library only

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
| `WithToolStream(bool)` | Forward GLM's non-standard `tool_stream: true` on **streaming** requests that carry tools, so GLM-5.2 emits tool-call arguments incrementally as standard `delta.tool_calls` fragments (off by default; non-GLM backends ignore the field) |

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
