// Package proxy provides an Anthropic Messages API proxy that can either
// translate requests to OpenAI Chat Completions format or forward them
// unchanged (passthrough) to an upstream Anthropic-compatible endpoint.
//
// Based on github.com/vruru/anthropic-openai-proxy (MIT License).
package proxy

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"time"
)

// ── Anthropic Types ──────────────────────────────────────────────

type AnthropicRequest struct {
	Model         string                   `json:"model"`
	System        json.RawMessage          `json:"system,omitempty"`
	Messages      []AnthropicMessage       `json:"messages"`
	Tools         []AnthropicTool          `json:"tools,omitempty"`
	ToolChoice    *AnthropicToolChoice     `json:"tool_choice,omitempty"`
	Thinking      *AnthropicThinkingConfig `json:"thinking,omitempty"`
	Stream        bool                     `json:"stream,omitempty"`
	MaxTokens     int                      `json:"max_tokens,omitempty"`
	Temperature   *float64                 `json:"temperature,omitempty"`
	TopP          *float64                 `json:"top_p,omitempty"`
	TopK          *int                     `json:"top_k,omitempty"`
	StopSequences []string                 `json:"stop_sequences,omitempty"`
	Metadata      json.RawMessage          `json:"metadata,omitempty"`

	// Spec extensions (preserved on echo; mostly inert when targeting an
	// OpenAI-compatible upstream that doesn't understand them).
	ServiceTier  string                 `json:"service_tier,omitempty"`  // "auto" | "standard_only"
	Container    string                 `json:"container,omitempty"`
	InferenceGeo string                 `json:"inference_geo,omitempty"`
	OutputConfig json.RawMessage        `json:"output_config,omitempty"`
	CacheControl *CacheControlEphemeral `json:"cache_control,omitempty"`
	MCPServers   json.RawMessage        `json:"mcp_servers,omitempty"`
	ContextManagement json.RawMessage   `json:"context_management,omitempty"`
	Betas        []string               `json:"betas,omitempty"`

	// vLLM-specific passthrough fields (forwarded to gateway)
	KVTransferParams   json.RawMessage `json:"kv_transfer_params,omitempty"`
	ChatTemplateKwargs json.RawMessage `json:"chat_template_kwargs,omitempty"`
}

// AnthropicThinkingConfig enables/disables extended thinking on the request.
//   - Type: "enabled" | "disabled" | "adaptive"
//   - Display: "" (default, full thinking emitted) | "omitted" (no thinking_delta;
//     a single signature_delta is emitted between content_block_start and
//     content_block_stop on the thinking block)
type AnthropicThinkingConfig struct {
	Type         string `json:"type"`
	BudgetTokens int    `json:"budget_tokens,omitempty"`
	Display      string `json:"display,omitempty"`
}

type AnthropicMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

// ContentBlock represents an Anthropic content block. Different block types
// use different subsets of fields.
type ContentBlock struct {
	Type string `json:"type"`

	// text
	Text string `json:"text,omitempty"`

	// text with citations (any of the 5 citation location types)
	Citations []Citation `json:"citations,omitempty"`

	// image
	Source *ContentSource `json:"source,omitempty"`

	// tool_use / server_tool_use
	ID    string          `json:"id,omitempty"`
	Name  string          `json:"name,omitempty"`
	Input json.RawMessage `json:"input,omitempty"`

	// tool_result / web_search_tool_result
	ToolUseID string          `json:"tool_use_id,omitempty"`
	Content   json.RawMessage `json:"content,omitempty"`
	IsError   *bool           `json:"is_error,omitempty"`

	// thinking
	Thinking  string `json:"thinking,omitempty"`
	Signature string `json:"signature,omitempty"`

	// redacted_thinking (safety-filtered, opaque base64)
	Data string `json:"data,omitempty"`

	// tool_reference
	ToolName string `json:"tool_name,omitempty"`

	// document
	Title   string `json:"title,omitempty"`
	Context string `json:"context,omitempty"`

	// search_result
	SearchSource string `json:"-"` // alias for `source` when type=search_result
	// `source` is reused via ContentSource for both image and search_result/document

	// prompt-caching breakpoint
	CacheControl *CacheControlEphemeral `json:"cache_control,omitempty"`
}

// ImageSource is kept as an alias of ContentSource for backwards compatibility
// with code constructing image blocks; new code should use ContentSource.
type ImageSource = ContentSource

// ContentSource is the polymorphic source field on image, document, and
// search_result blocks. Different fields are used depending on Type.
//
// Note: search_result blocks use a bare string for `source` rather than an
// object; UnmarshalJSON below transparently accepts that form by stashing
// the string in the URL field with Type="_string".
type ContentSource struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type,omitempty"` // image, document
	Data      string `json:"data,omitempty"`       // base64 source
	URL       string `json:"url,omitempty"`        // url source
	Content   any    `json:"content,omitempty"`    // text/content_block source
	Title     string `json:"title,omitempty"`      // search_result
}

// UnmarshalJSON accepts either a JSON object (typed source) or a bare JSON
// string (which is how `search_result.source` is serialized).
func (c *ContentSource) UnmarshalJSON(data []byte) error {
	if len(data) > 0 && data[0] == '"' {
		var s string
		if err := json.Unmarshal(data, &s); err != nil {
			return err
		}
		c.Type = "_string"
		c.URL = s
		return nil
	}
	type alias ContentSource
	return json.Unmarshal(data, (*alias)(c))
}

// MarshalJSON emits the original bare-string form for sources that were
// parsed from a JSON string (Type="_string").
func (c ContentSource) MarshalJSON() ([]byte, error) {
	if c.Type == "_string" {
		return json.Marshal(c.URL)
	}
	type alias ContentSource
	return json.Marshal(alias(c))
}

// MarshalJSON serializes a ContentBlock and ensures the SDK-required fields
// for streaming accumulation are always present even when empty. Specifically:
//   - text blocks always emit `text` (default "")
//   - thinking blocks always emit `thinking` (default "")
//
// Without this, anthropic-sdk-go's content_block_start handler skips
// initialization and later text_delta/thinking_delta events fail to attach.
func (cb ContentBlock) MarshalJSON() ([]byte, error) {
	type alias ContentBlock
	raw, err := json.Marshal(alias(cb))
	if err != nil {
		return nil, err
	}
	switch cb.Type {
	case "text", "thinking":
		// Fast path: field already present (non-empty).
		key := cb.Type
		var probe map[string]json.RawMessage
		if err := json.Unmarshal(raw, &probe); err != nil {
			return raw, nil
		}
		if _, ok := probe[key]; ok {
			return raw, nil
		}
		probe[key] = json.RawMessage(`""`)
		return json.Marshal(probe)
	}
	return raw, nil
}

// Citation is the union of all five Anthropic citation location types:
// char_location, page_location, content_block_location,
// web_search_result_location, and search_result_location. Only the fields
// relevant to the `Type` are populated.
type Citation struct {
	Type      string `json:"type"`
	CitedText string `json:"cited_text,omitempty"`

	// char_location, page_location, content_block_location
	DocumentIndex int    `json:"document_index,omitempty"`
	DocumentTitle string `json:"document_title,omitempty"`

	// char_location
	StartCharIndex int `json:"start_char_index,omitempty"`
	EndCharIndex   int `json:"end_char_index,omitempty"`

	// page_location
	StartPageNumber int `json:"start_page_number,omitempty"`
	EndPageNumber   int `json:"end_page_number,omitempty"`

	// content_block_location, search_result_location
	StartBlockIndex int `json:"start_block_index,omitempty"`
	EndBlockIndex   int `json:"end_block_index,omitempty"`

	// web_search_result_location
	URL            string `json:"url,omitempty"`
	Title          string `json:"title,omitempty"`
	EncryptedIndex string `json:"encrypted_index,omitempty"`

	// search_result_location
	Source            string `json:"source,omitempty"`
	SearchResultIndex int    `json:"search_result_index,omitempty"`
}

type AnthropicTool struct {
	// Type is "custom" (default) or one of the server-tool variants such as
	// "bash_20250124", "code_execution_20250522", "web_search_20250305",
	// "web_fetch_20250910", "text_editor_20250728", "memory_20250818",
	// "tool_search_tool_bm25", etc. We preserve the field for echo
	// round-tripping; OpenAI-compatible upstreams only understand custom tools.
	Type         string                  `json:"type,omitempty"`
	Name         string                  `json:"name"`
	Description  string                  `json:"description,omitempty"`
	InputSchema  json.RawMessage         `json:"input_schema,omitempty"`
	DeferLoading *bool                   `json:"defer_loading,omitempty"`
	Strict       *bool                   `json:"strict,omitempty"`
	CacheControl *CacheControlEphemeral  `json:"cache_control,omitempty"`

	// Server-tool extra fields (preserved on round-trip even if upstream
	// can't act on them).
	AllowedDomains    []string         `json:"allowed_domains,omitempty"`
	BlockedDomains    []string         `json:"blocked_domains,omitempty"`
	MaxUses           int              `json:"max_uses,omitempty"`
	MaxContentTokens  int              `json:"max_content_tokens,omitempty"`
	UserLocation      json.RawMessage  `json:"user_location,omitempty"`
	MaxCharacters     int              `json:"max_characters,omitempty"`
	UseCache          *bool            `json:"use_cache,omitempty"`
	Citations         *CitationsConfig `json:"citations,omitempty"`
	AllowedCallers    []string         `json:"allowed_callers,omitempty"`
}

// CacheControlEphemeral represents `cache_control: {type:"ephemeral", ttl:"5m"|"1h"}`
// used for prompt caching breakpoints on text/image/document/tool_use/
// tool_result blocks, system blocks, and tool definitions.
type CacheControlEphemeral struct {
	Type string `json:"type"`          // "ephemeral"
	TTL  string `json:"ttl,omitempty"` // "5m" | "1h"
}

// CitationsConfig enables/disables citation generation on a content source
// (e.g. documents, web_fetch results).
type CitationsConfig struct {
	Enabled bool `json:"enabled"`
}

// AnthropicToolChoice represents the tool_choice request field.
// Type is one of "auto", "any", "tool", "none".
type AnthropicToolChoice struct {
	Type                   string `json:"type"`
	Name                   string `json:"name,omitempty"`
	DisableParallelToolUse bool   `json:"disable_parallel_tool_use,omitempty"`
}

type AnthropicResponse struct {
	ID           string         `json:"id"`
	Type         string         `json:"type"`
	Role         string         `json:"role"`
	Content      []ContentBlock `json:"content"`
	Model        string         `json:"model"`
	StopReason   string         `json:"stop_reason"`
	StopSequence *string        `json:"stop_sequence"`
	Usage        AnthropicUsage `json:"usage"`

	// Spec extensions (echo-only when fronting an OpenAI-compatible upstream).
	ServiceTier string                 `json:"service_tier,omitempty"`
	Container   *AnthropicContainerRef `json:"container,omitempty"`

	// vLLM-specific passthrough
	KVTransferParams json.RawMessage `json:"kv_transfer_params,omitempty"`
}

// AnthropicContainerRef identifies the container associated with a response.
type AnthropicContainerRef struct {
	ID string `json:"id"`
}

type AnthropicUsage struct {
	InputTokens             int  `json:"input_tokens"`
	OutputTokens            int  `json:"output_tokens"`
	CacheCreationInputTokens *int `json:"cache_creation_input_tokens,omitempty"`
	CacheReadInputTokens     *int `json:"cache_read_input_tokens,omitempty"`
}

// AnthropicCountTokensRequest is the body for POST /v1/messages/count_tokens.
type AnthropicCountTokensRequest struct {
	Model      string               `json:"model"`
	Messages   []AnthropicMessage   `json:"messages"`
	System     json.RawMessage      `json:"system,omitempty"`
	Tools      []AnthropicTool      `json:"tools,omitempty"`
	ToolChoice *AnthropicToolChoice `json:"tool_choice,omitempty"`

	ChatTemplateKwargs json.RawMessage `json:"chat_template_kwargs,omitempty"`
}

// AnthropicCountTokensResponse is the response for POST /v1/messages/count_tokens.
type AnthropicCountTokensResponse struct {
	InputTokens       int                         `json:"input_tokens"`
	ContextManagement *AnthropicContextManagement `json:"context_management,omitempty"`
}

type AnthropicContextManagement struct {
	OriginalInputTokens int `json:"original_input_tokens"`
}

// ── OpenAI Types ─────────────────────────────────────────────────

type OAIRequest struct {
	Model               string            `json:"model"`
	Messages            []OAIMessage      `json:"messages"`
	Tools               []OAITool         `json:"tools,omitempty"`
	ToolChoice          interface{}       `json:"tool_choice,omitempty"`
	ParallelToolCalls   *bool             `json:"parallel_tool_calls,omitempty"`
	Stream              bool              `json:"stream,omitempty"`
	StreamOptions       *OAIStreamOptions `json:"stream_options,omitempty"`
	// ToolStream enables GLM's streaming of tool-call parameter fragments
	// (the non-standard `tool_stream` field). GLM-5.2 surfaces tool arguments
	// incrementally as standard OpenAI `delta.tool_calls[*].function.arguments`
	// chunks only when this is set alongside `stream=true`. Non-GLM
	// OpenAI-compatible backends ignore the field; strict ones may reject it,
	// so it is opt-in (see WithToolStream).
	ToolStream          *bool             `json:"tool_stream,omitempty"`
	MaxTokens           int               `json:"max_tokens,omitempty"`
	MaxCompletionTokens int               `json:"max_completion_tokens,omitempty"`
	Temperature         *float64          `json:"temperature,omitempty"`
	TopP                *float64          `json:"top_p,omitempty"`
	TopK                *int              `json:"top_k,omitempty"`
	Stop                []string          `json:"stop,omitempty"`
	Metadata            json.RawMessage   `json:"metadata,omitempty"`

	// vLLM-specific passthrough
	KVTransferParams   json.RawMessage `json:"kv_transfer_params,omitempty"`
	ChatTemplateKwargs json.RawMessage `json:"chat_template_kwargs,omitempty"`
}

// OAIStreamOptions controls streaming response behavior.
type OAIStreamOptions struct {
	IncludeUsage         bool `json:"include_usage,omitempty"`
	ContinuousUsageStats bool `json:"continuous_usage_stats,omitempty"`
}

// OAINamedToolChoice represents tool_choice when a specific function is required.
type OAINamedToolChoice struct {
	Type     string                     `json:"type"`
	Function OAINamedToolChoiceFunction `json:"function"`
}

type OAINamedToolChoiceFunction struct {
	Name string `json:"name"`
}

type OAIMessage struct {
	Role             string          `json:"role"`
	Content          json.RawMessage `json:"content,omitempty"`
	ReasoningContent string          `json:"reasoning_content,omitempty"`
	Reasoning        string          `json:"reasoning,omitempty"`
	ToolCalls        []OAIToolCall   `json:"tool_calls,omitempty"`
	ToolCallID       string          `json:"tool_call_id,omitempty"`
	Name             string          `json:"name,omitempty"`
}

// GetReasoning returns the reasoning text from either field name (different
// OpenAI-compatible backends use different conventions).
func (m OAIMessage) GetReasoning() string {
	if m.ReasoningContent != "" {
		return m.ReasoningContent
	}
	return m.Reasoning
}

type OAIToolCall struct {
	Index    int         `json:"index"`
	ID       string      `json:"id,omitempty"`
	Type     string      `json:"type,omitempty"`
	Function OAIFunction `json:"function"`
}

type OAIFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type OAITool struct {
	Type     string          `json:"type"`
	Function OAIToolFunction `json:"function"`
}

type OAIToolFunction struct {
	Name         string          `json:"name"`
	Description  string          `json:"description,omitempty"`
	Parameters   json.RawMessage `json:"parameters,omitempty"`
	DeferLoading *bool           `json:"defer_loading,omitempty"`
}

type OAIResponse struct {
	ID      string      `json:"id"`
	Object  string      `json:"object"`
	Model   string      `json:"model,omitempty"`
	Choices []OAIChoice `json:"choices"`
	Usage   *OAIUsage   `json:"usage,omitempty"`

	KVTransferParams json.RawMessage `json:"kv_transfer_params,omitempty"`
}

type OAIChoice struct {
	Index        int        `json:"index"`
	Message      OAIMessage `json:"message"`
	FinishReason string     `json:"finish_reason"`
	// StopReason is a vLLM extension that carries the matched stop string
	// when finish_reason is "stop" because of a stop_sequences match.
	StopReason string `json:"stop_reason,omitempty"`
}

type OAIUsage struct {
	PromptTokens        int                     `json:"prompt_tokens"`
	CompletionTokens    int                     `json:"completion_tokens"`
	PromptTokensDetails *OAIPromptTokensDetails `json:"prompt_tokens_details,omitempty"`
}

// OAIPromptTokensDetails captures cache-token breakdown that OpenAI/vLLM expose
// under usage.prompt_tokens_details. We map cached_tokens to Anthropic's
// cache_read_input_tokens.
type OAIPromptTokensDetails struct {
	CachedTokens int `json:"cached_tokens,omitempty"`
}

type OAIStreamChunk struct {
	ID      string            `json:"id"`
	Object  string            `json:"object"`
	Model   string            `json:"model,omitempty"`
	Choices []OAIStreamChoice `json:"choices"`
	Usage   *OAIUsage         `json:"usage,omitempty"`
}

type OAIStreamChoice struct {
	Index        int      `json:"index"`
	Delta        OAIDelta `json:"delta"`
	FinishReason string   `json:"finish_reason,omitempty"`
	// StopReason is a vLLM extension carrying the matched stop string.
	StopReason string `json:"stop_reason,omitempty"`
}

type OAIDelta struct {
	Role             string        `json:"role,omitempty"`
	Content          string        `json:"content,omitempty"`
	ReasoningContent string        `json:"reasoning_content,omitempty"`
	Reasoning        string        `json:"reasoning,omitempty"`
	ToolCalls        []OAIToolCall `json:"tool_calls,omitempty"`
}

// ReasoningText returns reasoning content from whichever field the upstream populated.
func (d OAIDelta) ReasoningText() string {
	if d.ReasoningContent != "" {
		return d.ReasoningContent
	}
	return d.Reasoning
}

// ── Anthropic SSE Event Types ────────────────────────────────────

type MessageStartEvent struct {
	Type    string                   `json:"type"`
	Message MessageStartEventMessage `json:"message"`
}

type MessageStartEventMessage struct {
	ID           string            `json:"id"`
	Type         string            `json:"type"`
	Role         string            `json:"role"`
	Content      []ContentBlock    `json:"content"`
	Model        string            `json:"model"`
	StopReason   *string           `json:"stop_reason"`
	StopSequence *string           `json:"stop_sequence"`
	Usage        MessageStartUsage `json:"usage"`
}

type MessageStartUsage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
}

type ContentBlockStartEvent struct {
	Type         string       `json:"type"`
	Index        int          `json:"index"`
	ContentBlock ContentBlock `json:"content_block"`
}

type ContentBlockDeltaEvent struct {
	Type  string     `json:"type"`
	Index int        `json:"index"`
	Delta DeltaBlock `json:"delta"`
}

// DeltaBlock represents a delta inside content_block_delta. Different delta
// types use different fields.
type DeltaBlock struct {
	Type string `json:"type"`

	// text_delta
	Text string `json:"text,omitempty"`

	// thinking_delta
	Thinking string `json:"thinking,omitempty"`

	// signature_delta
	Signature string `json:"signature,omitempty"`

	// input_json_delta
	PartialJSON string `json:"partial_json,omitempty"`

	// citations_delta — emitted when a citation is appended to a text block
	Citation *Citation `json:"citation,omitempty"`
}

type ContentBlockStopEvent struct {
	Type  string `json:"type"`
	Index int    `json:"index"`
}

type MessageDeltaEvent struct {
	Type  string            `json:"type"`
	Delta MessageDelta      `json:"delta"`
	Usage MessageDeltaUsage `json:"usage"`
}

type MessageDelta struct {
	StopReason   string  `json:"stop_reason,omitempty"`
	StopSequence *string `json:"stop_sequence,omitempty"`
}

type MessageDeltaUsage struct {
	InputTokens          int  `json:"input_tokens,omitempty"`
	OutputTokens         int  `json:"output_tokens"`
	CacheReadInputTokens *int `json:"cache_read_input_tokens,omitempty"`
}

type MessageStopEvent struct {
	Type string `json:"type"`
}

// PingEvent is a keepalive event Anthropic sends every ~30s during long streams.
type PingEvent struct {
	Type string `json:"type"`
}

// StreamErrorEvent is emitted as `event: error` when the proxy encounters
// a fatal error mid-stream.
type StreamErrorEvent struct {
	Type  string       `json:"type"`
	Error ErrorDetails `json:"error"`
}

// ── Model List Types ─────────────────────────────────────────────

// AnthropicModelList is the response format for GET /v1/models (Anthropic format).
type AnthropicModelList struct {
	Data    []AnthropicModel `json:"data"`
	HasMore bool             `json:"has_more"`
	FirstID string           `json:"first_id,omitempty"`
	LastID  string           `json:"last_id,omitempty"`
}

// AnthropicModel represents a single model entry in Anthropic format.
type AnthropicModel struct {
	ID              string                    `json:"id"`
	Type            string                    `json:"type"`
	DisplayName     string                    `json:"display_name"`
	CreatedAt       string                    `json:"created_at,omitempty"`
	MaxInputTokens  int                       `json:"max_input_tokens,omitempty"`
	MaxTokens       int                       `json:"max_tokens,omitempty"`
	Capabilities    *AnthropicModelCapabilities `json:"capabilities,omitempty"`
}

// AnthropicModelCapabilities reports per-model feature support to clients.
// We populate this conservatively for translated upstream models since
// OpenAI-compatible /v1/models doesn't expose capability metadata.
type AnthropicModelCapabilities struct {
	Batch              *CapabilitySupport `json:"batch,omitempty"`
	Citations          *CapabilitySupport `json:"citations,omitempty"`
	CodeExecution      *CapabilitySupport `json:"code_execution,omitempty"`
	ImageInput         *CapabilitySupport `json:"image_input,omitempty"`
	PDFInput           *CapabilitySupport `json:"pdf_input,omitempty"`
	StructuredOutputs  *CapabilitySupport `json:"structured_outputs,omitempty"`
	Thinking           *ThinkingCapability `json:"thinking,omitempty"`
}

// CapabilitySupport is a `{"supported": bool}` flag used throughout the
// model capability schema.
type CapabilitySupport struct {
	Supported bool `json:"supported"`
}

// ThinkingCapability mirrors the spec's ThinkingCapability with nested type
// support flags.
type ThinkingCapability struct {
	Supported bool          `json:"supported"`
	Types     *ThinkingTypes `json:"types,omitempty"`
}

type ThinkingTypes struct {
	Adaptive *CapabilitySupport `json:"adaptive,omitempty"`
	Enabled  *CapabilitySupport `json:"enabled,omitempty"`
}

// OAIModelList is the response format for GET /v1/models (OpenAI format).
type OAIModelList struct {
	Object string     `json:"object"`
	Data   []OAIModel `json:"data"`
}

// OAIModel represents a single model entry in OpenAI format.
type OAIModel struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

// ── Error Types ──────────────────────────────────────────────────

type ErrorResponse struct {
	Type      string       `json:"type"`
	Error     ErrorDetails `json:"error"`
	RequestID string       `json:"request_id,omitempty"`
}

type ErrorDetails struct {
	Type    string `json:"type"`
	Message string `json:"message"`
}

// errorTypeForStatus returns the Anthropic error.type string corresponding to
// an HTTP status code, per https://docs.claude.com/en/api/errors.
func errorTypeForStatus(code int) string {
	switch code {
	case http.StatusBadRequest:
		return "invalid_request_error"
	case http.StatusUnauthorized:
		return "authentication_error"
	case http.StatusPaymentRequired:
		return "billing_error"
	case http.StatusForbidden:
		return "permission_error"
	case http.StatusNotFound:
		return "not_found_error"
	case http.StatusRequestEntityTooLarge:
		return "request_too_large"
	case http.StatusTooManyRequests:
		return "rate_limit_error"
	case http.StatusGatewayTimeout:
		return "timeout_error"
	case http.StatusServiceUnavailable, 529:
		return "overloaded_error"
	default:
		return "api_error"
	}
}

// generateRequestID returns a `req_<hex>` request identifier suitable for the
// `request_id` field of an error response.
func generateRequestID() string {
	var b [12]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("req_%d", time.Now().UnixNano())
	}
	return "req_" + hex.EncodeToString(b[:])
}

// NewError constructs an Anthropic-shaped error response for the given HTTP
// status code, mapping the code to the proper error.type and attaching a
// fresh request_id.
func NewError(code int, message string) ErrorResponse {
	return ErrorResponse{
		Type: "error",
		Error: ErrorDetails{
			Type:    errorTypeForStatus(code),
			Message: message,
		},
		RequestID: generateRequestID(),
	}
}
