# anthropic-openai-proxy-go

A zero-dependency Go library that proxies [Anthropic Messages API](https://docs.anthropic.com/en/api/messages) requests to OpenAI-compatible endpoints. Point any Anthropic SDK client ([anthropic-sdk-go](https://github.com/anthropics/anthropic-sdk-go), Claude Code, …) at Ollama, vLLM, LM Studio, or any other `chat/completions` backend.

## Features

**Modes**
- **Translate** — Anthropic Messages API ↔ OpenAI Chat Completions
- **Passthrough** — reverse-proxy Anthropic requests unchanged (headers, query, body) to an Anthropic-compatible upstream, flushing each SSE event immediately

**Streaming**
- Full SSE translation with thinking blocks and `signature_delta`
- Spec-correct multi-line `data:` handling; keep-alive comments ignored
- Idempotent close-event flush on EOF/abort — clients never hang when upstream drops without `[DONE]`
- Mid-stream upstream errors become `event: error`

**Content & tools**
- Thinking/reasoning (`reasoning_content`/`reasoning` ↔ `thinking`), images (base64 + URL), documents, search results, and all citation types
- Tool use: `tool_use` / `tool_result` (with `is_error`), every `tool_choice` shape, `strict`, GLM `tool_stream` (opt-in); Anthropic-hosted server tools are not advertised upstream
- Structured outputs: `output_config.format` → `response_format`; `output_config.effort` → `reasoning_effort` (opt-in)
- Mid-conversation `role: "system"` messages forwarded in place; `thinking.display: "omitted"` honored
- Tool schemas: `$ref` / `$defs` inlined for structured-output backends (vLLM grammar, Outlines, Ollama)
- Prompt caching: `cache_control` breakpoints accepted; `cached_tokens` surfaced as `cache_read_input_tokens` and excluded from `input_tokens`, as in the Anthropic usage model

**Transport**
- Pooled keep-alive upstream connections with HTTP/2, sized for parallel-subagent fan-out
- O(n) streaming translation (no quadratic buffering on long responses)
- Gzip: gzipped client request bodies decoded in translate mode; upstream bodies optionally compressed via `WithRequestGzip`

**Spec fidelity**
- HTTP-status-driven `error.type` mapping, full stop-reason coverage, spec-compliant `GET /v1/models`
- `POST /v1/messages/count_tokens` (forwards to upstream `/tokenize` in translate mode; byte-length estimate when the upstream has none)
- Upstream `Retry-After` and `error.message` passed through on errors
- Sampling params, `metadata`, and vLLM extensions (`kv_transfer_params`, `chat_template_kwargs`, `defer_loading`) forwarded

## Install

```bash
go get github.com/kyungw00k/anthropic-openai-proxy-go
```

## Usage

### Translate Mode

```go
srv := proxy.NewServer(
    "http://localhost:11434/v1/chat/completions", // Ollama, vLLM, etc.
    "your-api-key",
    proxy.WithModelMap(map[string]string{
        "claude-sonnet-4-6":         "llama3.1:70b",
        "claude-haiku-4-5-20251001": "llama3.1:8b",
    }),
)
http.ListenAndServe(":18900", srv.Handler())
```

### Passthrough Mode

```go
srv := proxy.NewPassthroughServer("https://api.anthropic.com", "sk-ant-xxx")
http.ListenAndServe(":18900", srv.Handler())
```

### With anthropic-sdk-go

```go
client := anthropic.NewClient(
    option.WithBaseURL("http://127.0.0.1:18900"),
    option.WithAPIKey("any-key"),
)
```

## Daemon

`cmd/daemon` runs the proxy as a standalone service with graceful shutdown:

```bash
GATEWAY_URL=http://localhost:11434/v1/chat/completions \
ANTHROPIC_AUTH_TOKEN=ollama \
go run ./cmd/daemon
```

| Env | Default | Description |
|-----|---------|-------------|
| `GATEWAY_URL` | — (required) | OpenAI-compatible `/v1/chat/completions` endpoint |
| `ANTHROPIC_AUTH_TOKEN` | — | Bearer token for the gateway |
| `PROXY_ADDR` | `127.0.0.1:18900` | Listen address |
| `ANTHROPIC_DEFAULT_MODEL` | `glm-5-fp8` | Upstream model for unmapped Claude names |
| `ANTHROPIC_DEFAULT_{SONNET,OPUS,HAIKU}_MODEL` | default model | Per-tier model overrides |
| `UPSTREAM_GZIP` | `auto` | `off` \| `on` \| `auto` — gzip request bodies to the gateway (see below) |
| `UPSTREAM_REASONING_EFFORT` | — | `1` forwards `output_config.effort` as `reasoning_effort` |

## API

```go
proxy.NewServer(gatewayURL, gatewayKey string, opts ...Option) *Server       // translate
proxy.NewPassthroughServer(baseURL, authToken string, opts ...Option) *Server // passthrough
```

### Options

| Option | Description |
|--------|-------------|
| `WithModelMap(map[string]string)` | Claude model name → upstream model name |
| `WithHTTPClient(*http.Client)` | Custom HTTP client for upstream requests |
| `WithToolStream(bool)` | Send GLM's non-standard `tool_stream: true` on streaming tool requests so tool arguments arrive as incremental `delta.tool_calls` fragments (off by default) |
| `WithReasoningEffort(bool)` | Forward `output_config.effort` as OpenAI `reasoning_effort` (`xhigh`/`max` → `high`). Off by default: backends serving non-reasoning models may reject it |
| `WithRequestGzip(GzipRequestMode)` | Gzip request bodies to the upstream. `GzipRequestOff` (default) \| `GzipRequestOn` (always; errors surface as-is) \| `GzipRequestAuto` (probe once; on a 400/415 rejection retry uncompressed and cache the decision). Bodies < 1 KiB are never compressed. Pays off on slow/metered links — JSON compresses 4–8×; many backends (vLLM/FastAPI) reject it, hence the default |

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/messages` | Proxy handler |
| POST | `/v1/messages/count_tokens` | Token counting |
| GET | `/v1/models` | Model list |
| GET | `/health` | Health check |

## Translation Reference

| Anthropic | OpenAI |
|-----------|--------|
| `thinking` content block (`thinking` + `signature`) | `reasoning_content` / `reasoning` field |
| `tool_use` content block | `tool_calls` array |
| `tool_result` block (`user` role) | `tool` role message (+ follow-up `user` message for embedded images) |
| `tool_choice: auto` / `any` / `none` / `tool` | `tool_choice: "auto"` / `"required"` / `"none"` / `{type:"function",...}` |
| `image` block (`base64` / `url` source) | `image_url` with data URI / URL |
| `system` (string or blocks), `role: "system"` in `messages` | `system` role message |
| `output_config.format` (`json_schema`) | `response_format` (`json_schema`, strict) |
| `tools[].strict` | `tools[].function.strict` |
| `usage.input_tokens` + `cache_read_input_tokens` | `prompt_tokens` (includes `cached_tokens`) |
| `top_k`, `metadata`, `kv_transfer_params`, `chat_template_kwargs` | forwarded as-is |
| `stop_reason: "tool_use"` / `"end_turn"` / `"max_tokens"` | `finish_reason: "tool_calls"` / `"stop"` / `"length"` |
| `signature_delta` SSE event | synthesized after thinking block ends |
| `POST /v1/messages/count_tokens` | `POST /v1/tokenize` (vLLM convention; ~4 bytes/token estimate on 404/405) |
| `GET /v1/models` | `GET /v1/models` |

## License

MIT. Based on [vruru/anthropic-openai-proxy](https://github.com/vruru/anthropic-openai-proxy).
