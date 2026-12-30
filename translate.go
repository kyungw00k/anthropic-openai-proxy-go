package proxy

import (
	"bytes"
	"cmp"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

// ModelMapper is a function that maps a model name to another.
// If no mapping is needed, it should return the original name.
type ModelMapper func(model string) string

// claudeCodeBillingHeaderPrefix is the prefix Claude Code prepends to its
// system prompt; it contains a per-request hash that defeats prefix caching,
// so we strip it (matching vLLM's behavior).
const claudeCodeBillingHeaderPrefix = "x-anthropic-billing-header"

// newSignature returns a 32-char hex signature for thinking blocks. Anthropic
// SDK clients use this opaque value when echoing thinking blocks back to the
// API; we generate a unique one for every block.
func newSignature() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("sig_%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(b[:])
}

// documentBlockText extracts a textual representation of a `document` content
// block for OpenAI-compatible upstreams (which don't understand documents
// natively). Plain-text sources are inlined; PDF sources fall back to their
// title/context so the SDK echo round-trip preserves intent.
func documentBlockText(block ContentBlock) string {
	if block.Source == nil {
		return ""
	}
	switch block.Source.Type {
	case "text":
		if s, ok := block.Source.Content.(string); ok {
			return s
		}
	case "content":
		// `content` source is an array of text blocks
		if items, ok := block.Source.Content.([]interface{}); ok {
			var parts []string
			for _, it := range items {
				if m, ok := it.(map[string]interface{}); ok {
					if t, ok := m["text"].(string); ok {
						parts = append(parts, t)
					}
				}
			}
			return strings.Join(parts, "\n")
		}
	}
	if block.Title != "" {
		return "[document: " + block.Title + "]"
	}
	return ""
}

// searchResultBlockText flattens a search_result block's content array into
// plain text segments.
func searchResultBlockText(block ContentBlock) []string {
	if len(block.Content) == 0 {
		return nil
	}
	var items []ContentBlock
	if err := json.Unmarshal(block.Content, &items); err != nil {
		return nil
	}
	var out []string
	for _, it := range items {
		if it.Type == "text" && it.Text != "" {
			out = append(out, it.Text)
		}
	}
	return out
}

// imageSourceToURL converts an Anthropic image source to an OpenAI-compatible
// `image_url` URL. Both base64 and url source types are supported.
//
// The Anthropic spec restricts base64 media_type to image/jpeg, image/png,
// image/gif, image/webp; if a different value is supplied we still accept
// it but pass it through unchanged so an SDK-validating upstream surfaces
// the proper error.
func imageSourceToURL(src *ContentSource) string {
	if src == nil {
		return ""
	}
	if src.Type == "url" {
		return src.URL
	}
	mediaType := src.MediaType
	if mediaType == "" {
		mediaType = "image/jpeg"
	}
	return fmt.Sprintf("data:%s;base64,%s", mediaType, src.Data)
}

// allowedImageMediaTypes lists the base64 image media types accepted per
// the Anthropic Messages API spec.
var allowedImageMediaTypes = map[string]bool{
	"image/jpeg": true,
	"image/png":  true,
	"image/gif":  true,
	"image/webp": true,
}

// validateImageMediaType returns an error if a base64 image source declares
// a media_type outside the spec-allowed set.
func validateImageMediaType(src *ContentSource) error {
	if src == nil || src.Type != "base64" {
		return nil
	}
	if src.MediaType == "" {
		return nil // tolerate missing — imageSourceToURL defaults to image/jpeg
	}
	if !allowedImageMediaTypes[src.MediaType] {
		return fmt.Errorf("unsupported image media_type %q (allowed: image/jpeg, image/png, image/gif, image/webp)", src.MediaType)
	}
	return nil
}

// extractSystemText flattens an Anthropic `system` field (string or list of
// content blocks) into plain text, stripping Claude Code's billing header.
func extractSystemText(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	if isJSONString(raw) {
		var s string
		_ = json.Unmarshal(raw, &s)
		return s
	}
	var blocks []ContentBlock
	if err := json.Unmarshal(raw, &blocks); err != nil {
		return ""
	}
	var b strings.Builder
	for _, block := range blocks {
		if block.Type != "text" || block.Text == "" {
			continue
		}
		if strings.HasPrefix(block.Text, claudeCodeBillingHeaderPrefix) {
			continue
		}
		b.WriteString(block.Text)
	}
	return b.String()
}

// translateToolChoice maps Anthropic tool_choice to the OpenAI shape.
// Returns nil when no choice is set (caller may default to "auto" if tools exist).
func translateToolChoice(c *AnthropicToolChoice) interface{} {
	if c == nil {
		return nil
	}
	switch c.Type {
	case "auto":
		return "auto"
	case "any":
		return "required"
	case "none":
		return "none"
	case "tool", "function":
		// "function" is not a valid Anthropic value, but some SDK clients
		// configured for OpenAI semantics send it. Treat it as an alias
		// for "tool" so a forced named tool call still works.
		return OAINamedToolChoice{
			Type:     "function",
			Function: OAINamedToolChoiceFunction{Name: c.Name},
		}
	}
	// Unknown type with a Name set: best-effort treat as a named tool choice.
	if c.Name != "" {
		return OAINamedToolChoice{
			Type:     "function",
			Function: OAINamedToolChoiceFunction{Name: c.Name},
		}
	}
	return nil
}

// isJSONString reports whether raw is a JSON string literal. Dispatching on
// the first byte avoids a failed string-typed Unmarshal that would scan a
// whole block array before a second, successful parse.
func isJSONString(raw json.RawMessage) bool {
	t := bytes.TrimLeft(raw, " \t\r\n")
	return len(t) > 0 && t[0] == '"'
}

// translateOutputConfig maps Anthropic's output_config onto the OpenAI request:
// format {type:"json_schema", schema} → response_format, effort → reasoning_effort.
func translateOutputConfig(raw json.RawMessage, req *OAIRequest, withEffort bool) {
	var oc struct {
		Effort string `json:"effort"`
		Format *struct {
			Type   string          `json:"type"`
			Schema json.RawMessage `json:"schema"`
		} `json:"format"`
	}
	if len(raw) == 0 || json.Unmarshal(raw, &oc) != nil {
		return
	}
	if oc.Format != nil && oc.Format.Type == "json_schema" && len(oc.Format.Schema) > 0 {
		req.ResponseFormat, _ = json.Marshal(map[string]any{
			"type": "json_schema",
			"json_schema": map[string]any{
				"name":   "response",
				"schema": sanitizeInputSchema(oc.Format.Schema),
				"strict": true,
			},
		})
	}
	if withEffort {
		switch oc.Effort {
		case "low", "medium", "high":
			req.ReasoningEffort = oc.Effort
		case "xhigh", "max":
			// OpenAI's scale tops out at "high".
			req.ReasoningEffort = "high"
		}
	}
}

// isJSONObject reports whether s is a single JSON object. Anthropic
// tool_use.input must be an object, so tool-call arguments that parse as
// any other JSON value (array, string, number, null) are not usable as-is.
func isJSONObject(s string) bool {
	t := strings.TrimSpace(s)
	if !strings.HasPrefix(t, "{") {
		return false
	}
	var obj map[string]json.RawMessage
	return json.Unmarshal([]byte(t), &obj) == nil
}

// jsonString marshals s as a JSON string literal (encoded RawMessage).
func jsonString(s string) json.RawMessage {
	b, _ := json.Marshal(s)
	return b
}

// TranslateRequest converts an Anthropic Messages API request to OpenAI Chat Completions format.
// The mapModel function is used to translate model names; pass nil to use the model name as-is.
func TranslateRequest(body *AnthropicRequest, mapModel ModelMapper) (*OAIRequest, error) {
	if mapModel == nil {
		mapModel = func(m string) string { return m }
	}

	messages := make([]OAIMessage, 0, len(body.Messages)+1)

	if sysText := extractSystemText(body.System); sysText != "" {
		messages = append(messages, OAIMessage{
			Role:    "system",
			Content: jsonString(sysText),
		})
	}

	for _, msg := range body.Messages {
		switch msg.Role {
		case "user", "assistant":
		case "system":
			// Mid-conversation operator instruction (role:"system" inside
			// messages[]); OpenAI accepts system messages at any position.
			if t := extractSystemText(msg.Content); t != "" {
				messages = append(messages, OAIMessage{Role: "system", Content: jsonString(t)})
			}
			continue
		default:
			continue
		}
		if isJSONString(msg.Content) {
			messages = append(messages, OAIMessage{
				Role:    msg.Role,
				Content: msg.Content,
			})
			continue
		}

		var blocks []ContentBlock
		if err := json.Unmarshal(msg.Content, &blocks); err != nil {
			continue
		}

		messages = appendConvertedBlocks(messages, msg.Role, blocks)
	}

	maxTokens := body.MaxTokens
	if maxTokens == 0 {
		maxTokens = 4096
	}

	req := &OAIRequest{
		Model:               mapModel(body.Model),
		Messages:            messages,
		MaxTokens:           maxTokens,
		MaxCompletionTokens: maxTokens,
		Temperature:         body.Temperature,
		TopP:                body.TopP,
		TopK:                body.TopK,
		Metadata:            body.Metadata,
		KVTransferParams:    body.KVTransferParams,
		ChatTemplateKwargs:  body.ChatTemplateKwargs,
	}

	if len(body.StopSequences) > 0 {
		req.Stop = body.StopSequences
	}
	if body.Stream {
		req.Stream = true
		req.StreamOptions = &OAIStreamOptions{
			IncludeUsage:         true,
			ContinuousUsageStats: true,
		}
	}

	if len(body.Tools) > 0 {
		oaiTools := make([]OAITool, 0, len(body.Tools))
		for _, tool := range body.Tools {
			// Anthropic-hosted server tools (web_search_*, code_execution_*,
			// bash_*, ...) carry no input_schema and cannot run on an
			// OpenAI-compatible upstream; advertising them as functions
			// would invite calls nobody can execute.
			if tool.Type != "" && tool.Type != "custom" {
				continue
			}
			oaiTools = append(oaiTools, OAITool{
				Type: "function",
				Function: OAIToolFunction{
					Name:        tool.Name,
					Description: tool.Description,
					// Inline $ref/$defs so structured-output backends
					// (vLLM grammar, Outlines, Ollama) can honor schemas
					// generated by SDKs that emit $defs by default.
					Parameters:   sanitizeInputSchema(tool.InputSchema),
					DeferLoading: tool.DeferLoading,
					Strict:       tool.Strict,
				},
			})
		}
		req.Tools = oaiTools
	}

	if tc := translateToolChoice(body.ToolChoice); tc != nil {
		req.ToolChoice = tc
	} else if len(req.Tools) > 0 {
		// vLLM defaults to "auto" when tools are provided without an explicit choice.
		req.ToolChoice = "auto"
	}

	if body.ToolChoice != nil && body.ToolChoice.DisableParallelToolUse {
		f := false
		req.ParallelToolCalls = &f
	}

	if body.Thinking != nil && (body.Thinking.Type == "enabled" || body.Thinking.Type == "adaptive") {
		req.ChatTemplateKwargs = mergeThinkingKwargs(req.ChatTemplateKwargs, body.Thinking)
	}

	translateOutputConfig(body.OutputConfig, req, false)

	return req, nil
}

// mergeThinkingKwargs merges Anthropic's `thinking` config into vLLM's
// `chat_template_kwargs` (preserving any existing keys).
func mergeThinkingKwargs(existing json.RawMessage, t *AnthropicThinkingConfig) json.RawMessage {
	kw := map[string]interface{}{}
	if len(existing) > 0 {
		_ = json.Unmarshal(existing, &kw)
	}
	kw["enable_thinking"] = true
	if t.BudgetTokens > 0 {
		kw["thinking_budget"] = t.BudgetTokens
	}
	out, _ := json.Marshal(kw)
	return out
}

// appendConvertedBlocks converts a multi-block Anthropic message into one or
// more OpenAI messages and appends them to `out`.
func appendConvertedBlocks(out []OAIMessage, role string, blocks []ContentBlock) []OAIMessage {
	var (
		textParts      []string
		imageParts     []map[string]interface{}
		toolCalls      []OAIToolCall
		reasoningParts []string
	)

	for _, block := range blocks {
		switch block.Type {
		case "text":
			if block.Text != "" {
				textParts = append(textParts, block.Text)
			}
		case "image":
			if block.Source != nil {
				if err := validateImageMediaType(block.Source); err != nil {
					// Skip invalid images rather than aborting the whole
					// request — better behavior for echo round-trips where
					// the SDK may have already validated them.
					continue
				}
				if url := imageSourceToURL(block.Source); url != "" {
					imageParts = append(imageParts, map[string]interface{}{
						"type":      "image_url",
						"image_url": map[string]string{"url": url},
					})
				}
			}
		case "thinking":
			if block.Thinking != "" {
				reasoningParts = append(reasoningParts, block.Thinking)
			} else if block.Text != "" {
				// tolerate clients that mistakenly populate `text` for thinking
				reasoningParts = append(reasoningParts, block.Text)
			}
		case "redacted_thinking":
			// Safety-filtered, opaque content. Skip on the OpenAI side but
			// accept on input so SDK echo doesn't fail validation.
		case "tool_use", "server_tool_use":
			// server_tool_use (e.g. web_search) is rendered as a regular
			// function tool_call when forwarded to an OpenAI-compatible
			// gateway. The gateway will only succeed if it knows the tool;
			// otherwise it will surface an error, which is the right thing.
			toolCalls = append(toolCalls, OAIToolCall{
				ID:   block.ID,
				Type: "function",
				Function: OAIFunction{
					Name:      block.Name,
					Arguments: string(block.Input),
				},
			})
		case "tool_result", "web_search_tool_result":
			out = appendToolResult(out, role, block, &textParts)
		case "tool_reference":
			// Expanded inside tool_result handling; ignore at top level.
		case "document":
			// Best-effort PDF/document conversion for OpenAI-compatible upstreams
			// (which don't natively understand Anthropic document blocks):
			//   - PlainTextSource → inline text
			//   - URL/Base64 PDF → mention by title; downstream cannot ingest the bytes
			if t := documentBlockText(block); t != "" {
				textParts = append(textParts, t)
			}
		case "search_result":
			// search_result has a `content: []text` array. Flatten to plain text.
			textParts = append(textParts, searchResultBlockText(block)...)
		}
	}

	// Assistant tool_calls: emit a single assistant message bundling reasoning + text + calls.
	if len(toolCalls) > 0 {
		msg := OAIMessage{Role: "assistant", ToolCalls: toolCalls}
		if combined := strings.Join(reasoningParts, ""); combined != "" {
			msg.Reasoning = combined
		}
		if len(textParts) > 0 {
			msg.Content = jsonString(strings.Join(textParts, ""))
		} else {
			msg.Content = json.RawMessage("null")
		}
		return append(out, msg)
	}

	// User/assistant content with text and/or images.
	if len(imageParts) > 0 || len(textParts) > 0 || len(reasoningParts) > 0 {
		msg := OAIMessage{Role: role}
		if combined := strings.Join(reasoningParts, ""); combined != "" {
			msg.Reasoning = combined
		}
		if len(imageParts) > 0 {
			parts := make([]interface{}, 0, len(textParts)+len(imageParts))
			for _, t := range textParts {
				parts = append(parts, map[string]interface{}{"type": "text", "text": t})
			}
			for _, ip := range imageParts {
				parts = append(parts, ip)
			}
			b, _ := json.Marshal(parts)
			msg.Content = b
		} else if len(textParts) > 0 {
			msg.Content = jsonString(strings.Join(textParts, ""))
		}
		// Skip empty user messages with no content (matches vLLM behavior).
		if msg.Role == "user" && len(msg.Content) == 0 && msg.Reasoning == "" {
			return out
		}
		return append(out, msg)
	}

	return out
}

// toolErrorPrefix is prepended to tool_result content when the block has
// is_error=true. OpenAI's Chat Completions API has no native error flag on
// `tool` role messages, so we use a sentinel prefix to preserve the signal
// for the model. This is a minor lossy convention, but better than silently
// dropping the failure marker.
const toolErrorPrefix = "[tool_error] "

// appendToolResult converts a tool_result block. For user role this emits a
// `tool` role message (and optionally a follow-up user message carrying any
// images inside the tool result). For assistant role we cannot emit a `tool`
// role message, so the result is inlined as text.
func appendToolResult(
	out []OAIMessage,
	role string,
	block ContentBlock,
	textParts *[]string,
) []OAIMessage {
	isError := block.IsError != nil && *block.IsError

	if role != "user" {
		// Inline as text for assistant role.
		text, _ := splitToolResultContent(block.Content)
		if isError {
			text = toolErrorPrefix + text
		}
		if text != "" {
			*textParts = append(*textParts, "Tool result: "+text)
		}
		return out
	}

	resultText, imgURLs := splitToolResultContent(block.Content)
	if isError {
		resultText = toolErrorPrefix + resultText
	}

	out = append(out, OAIMessage{
		Role:       "tool",
		ToolCallID: block.ToolUseID,
		Content:    jsonString(resultText),
	})

	if len(imgURLs) > 0 {
		parts := make([]interface{}, 0, len(imgURLs))
		for _, url := range imgURLs {
			parts = append(parts, map[string]interface{}{
				"type":      "image_url",
				"image_url": map[string]string{"url": url},
			})
		}
		b, _ := json.Marshal(parts)
		out = append(out, OAIMessage{Role: "user", Content: b})
	}
	return out
}

// splitToolResultContent extracts text and image URLs from tool_result content.
func splitToolResultContent(raw json.RawMessage) (string, []string) {
	if len(raw) == 0 {
		return "", nil
	}
	if isJSONString(raw) {
		var s string
		_ = json.Unmarshal(raw, &s)
		return s, nil
	}
	var items []ContentBlock
	if err := json.Unmarshal(raw, &items); err != nil {
		return "", nil
	}
	var (
		textParts []string
		imgURLs   []string
	)
	for _, it := range items {
		switch it.Type {
		case "text":
			if it.Text != "" {
				textParts = append(textParts, it.Text)
			}
		case "image":
			if url := imageSourceToURL(it.Source); url != "" {
				imgURLs = append(imgURLs, url)
			}
		}
	}
	return strings.Join(textParts, "\n"), imgURLs
}

// TranslateResponse converts an OpenAI Chat Completions response to Anthropic format.
func TranslateResponse(oaiResp *OAIResponse, requestModel string) *AnthropicResponse {
	if len(oaiResp.Choices) == 0 {
		return &AnthropicResponse{
			ID: cmp.Or(oaiResp.ID, "msg_proxy_error"), Type: "message", Role: "assistant",
			Content: []ContentBlock{{Type: "text", Text: "No response from model"}},
			Model:   requestModel, StopReason: "end_turn",
		}
	}

	choice := oaiResp.Choices[0]
	msg := choice.Message
	content := []ContentBlock{}
	hasToolCalls := len(msg.ToolCalls) > 0

	if reasoning := msg.GetReasoning(); reasoning != "" {
		content = append(content, ContentBlock{
			Type:      "thinking",
			Thinking:  reasoning,
			Signature: newSignature(),
		})
	}

	// Text may accompany tool calls; Anthropic orders it before tool_use.
	if len(msg.Content) > 0 {
		var contentStr string
		if err := json.Unmarshal(msg.Content, &contentStr); err == nil && contentStr != "" {
			content = append(content, ContentBlock{Type: "text", Text: contentStr})
		}
	}

	if hasToolCalls {
		for _, tc := range msg.ToolCalls {
			input := json.RawMessage(tc.Function.Arguments)
			if !isJSONObject(tc.Function.Arguments) {
				// OpenAI streaming may emit truncated/partial JSON for tool
				// arguments, and some backends emit a valid JSON array or
				// scalar instead of an object. Anthropic's tool_use.input
				// must be a JSON object, so fall back to an empty object
				// rather than fabricating an unexpected `raw` parameter
				// that the model never asked for.
				input = json.RawMessage(`{}`)
			}
			content = append(content, ContentBlock{Type: "tool_use", ID: tc.ID, Name: tc.Function.Name, Input: input})
		}
	}

	if len(content) == 0 {
		content = append(content, ContentBlock{Type: "text", Text: ""})
	}

	stopReason := "end_turn"
	var stopSequence *string
	switch choice.FinishReason {
	case "tool_calls", "function_call":
		stopReason = "tool_use"
	case "length":
		stopReason = "max_tokens"
	case "content_filter":
		stopReason = "refusal"
	case "stop":
		if hasToolCalls {
			stopReason = "tool_use"
		} else if choice.StopReason != "" {
			// vLLM populates stop_reason on the choice with the matched stop
			// string; surface it as Anthropic's stop_sequence.
			stopReason = "stop_sequence"
			s := choice.StopReason
			stopSequence = &s
		}
	}

	usage := AnthropicUsage{}
	if oaiResp.Usage != nil {
		usage.OutputTokens = oaiResp.Usage.CompletionTokens
		var cached int
		usage.InputTokens, cached = oaiResp.Usage.split()
		if cached > 0 {
			usage.CacheReadInputTokens = &cached
		}
	}

	id := oaiResp.ID
	if id == "" {
		id = fmt.Sprintf("msg_%d", time.Now().UnixNano()/1000000)
	}

	// Prefer the model name returned by the upstream (it may have resolved
	// an alias or served a more specific snapshot) and fall back to the
	// originally requested model. We do not apply the model-map reverse
	// lookup; pass through whatever upstream reported.
	model := oaiResp.Model
	if model == "" {
		model = requestModel
	}

	return &AnthropicResponse{
		ID: id, Type: "message", Role: "assistant",
		Content: content, Model: model, StopReason: stopReason,
		StopSequence: stopSequence, Usage: usage,
		KVTransferParams: oaiResp.KVTransferParams,
	}
}

// TranslateModelList converts an OpenAI model list response to Anthropic format.
//
// The OpenAI /v1/models response carries no capability metadata, so we
// populate Anthropic's required `max_input_tokens`, `max_tokens`, and
// `capabilities` with conservative defaults so SDK clients that validate
// these fields (anthropic-sdk-go, anthropic-sdk-typescript) succeed.
func TranslateModelList(oaiList *OAIModelList) *AnthropicModelList {
	models := make([]AnthropicModel, len(oaiList.Data))
	for i, m := range oaiList.Data {
		createdAt := ""
		if m.Created > 0 {
			createdAt = time.Unix(m.Created, 0).UTC().Format(time.RFC3339)
		}
		models[i] = AnthropicModel{
			ID:             m.ID,
			Type:           "model",
			DisplayName:    m.ID,
			CreatedAt:      createdAt,
			MaxInputTokens: 200000,
			MaxTokens:      8192,
			Capabilities:   defaultModelCapabilities(),
		}
	}

	resp := &AnthropicModelList{
		Data:    models,
		HasMore: false,
	}
	if len(models) > 0 {
		resp.FirstID = models[0].ID
		resp.LastID = models[len(models)-1].ID
	}
	return resp
}

// defaultModelCapabilities returns a permissive capability set suitable for
// most modern OpenAI-compatible chat models behind the proxy.
func defaultModelCapabilities() *AnthropicModelCapabilities {
	yes := &CapabilitySupport{Supported: true}
	return &AnthropicModelCapabilities{
		Batch:             &CapabilitySupport{Supported: false},
		Citations:         &CapabilitySupport{Supported: false},
		CodeExecution:     &CapabilitySupport{Supported: false},
		ImageInput:        yes,
		PDFInput:          &CapabilitySupport{Supported: false},
		StructuredOutputs: yes,
		Thinking: &ThinkingCapability{
			Supported: true,
			Types: &ThinkingTypes{
				Enabled:  yes,
				Adaptive: &CapabilitySupport{Supported: false},
			},
		},
	}
}

// TranslateCountTokensRequest converts an Anthropic count_tokens request to
// the equivalent OpenAI Chat Completions shape (without max_tokens etc.) so it
// can be sent to an upstream tokenization endpoint.
func TranslateCountTokensRequest(body *AnthropicCountTokensRequest, mapModel ModelMapper) *OAIRequest {
	full := &AnthropicRequest{
		Model:              body.Model,
		System:             body.System,
		Messages:           body.Messages,
		Tools:              body.Tools,
		ToolChoice:         body.ToolChoice,
		ChatTemplateKwargs: body.ChatTemplateKwargs,
	}
	req, _ := TranslateRequest(full, mapModel)
	// count_tokens is non-generative; clear tokens/streaming fields.
	req.MaxTokens = 0
	req.MaxCompletionTokens = 0
	req.Stream = false
	req.StreamOptions = nil
	return req
}
