package proxy

import (
	"encoding/json"
	"fmt"
	"time"
)

// ModelMapper is a function that maps a model name to another.
// If no mapping is needed, it should return the original name.
type ModelMapper func(model string) string

// TranslateRequest converts an Anthropic Messages API request to OpenAI Chat Completions format.
// The mapModel function is used to translate model names; pass nil to use the model name as-is.
func TranslateRequest(body *AnthropicRequest, mapModel ModelMapper) (*OAIRequest, error) {
	if mapModel == nil {
		mapModel = func(m string) string { return m }
	}

	messages := []OAIMessage{}

	// Handle system message
	if len(body.System) > 0 {
		systemText := ""
		var systemStr string
		if err := json.Unmarshal(body.System, &systemStr); err == nil {
			systemText = systemStr
		} else {
			var systemBlocks []ContentBlock
			if err := json.Unmarshal(body.System, &systemBlocks); err == nil {
				for _, block := range systemBlocks {
					if block.Text != "" {
						if systemText != "" {
							systemText += "\n"
						}
						systemText += block.Text
					}
				}
			}
		}
		if systemText != "" {
			messages = append(messages, OAIMessage{
				Role:    "system",
				Content: json.RawMessage(fmt.Sprintf(`"%s"`, escapeJSON(systemText))),
			})
		}
	}

	// Handle messages
	for _, msg := range body.Messages {
		if msg.Role != "user" && msg.Role != "assistant" {
			continue
		}

		// Try parsing as string
		var contentStr string
		if err := json.Unmarshal(msg.Content, &contentStr); err == nil {
			messages = append(messages, OAIMessage{
				Role:    msg.Role,
				Content: msg.Content,
			})
			continue
		}

		// Parse as array of content blocks
		var blocks []ContentBlock
		if err := json.Unmarshal(msg.Content, &blocks); err != nil {
			continue
		}

		var textParts []string
		var imageParts []interface{}
		var toolCalls []OAIToolCall
		var toolResults []OAIMessage

		for _, block := range blocks {
			switch block.Type {
			case "text":
				textParts = append(textParts, block.Text)
			case "image":
				if block.Source != nil {
					imageURL := fmt.Sprintf("data:%s;base64,%s", block.Source.MediaType, block.Source.Data)
					imageParts = append(imageParts, map[string]interface{}{
						"type":      "image_url",
						"image_url": map[string]string{"url": imageURL},
					})
				}
			case "tool_use":
				toolCalls = append(toolCalls, OAIToolCall{
					ID:   block.ID,
					Type: "function",
					Function: OAIFunction{
						Name:      block.Name,
						Arguments: string(block.Input),
					},
				})
			case "tool_result":
				resultContent := ""
				var cs string
				if err := json.Unmarshal(block.Content, &cs); err == nil {
					resultContent = cs
				} else {
					var contentBlocks []ContentBlock
					if err := json.Unmarshal(block.Content, &contentBlocks); err == nil {
						for i, cb := range contentBlocks {
							if i > 0 {
								resultContent += "\n"
							}
							resultContent += cb.Text
						}
					}
				}
				contentJSON, _ := json.Marshal(resultContent)
				toolResults = append(toolResults, OAIMessage{
					Role:       "tool",
					ToolCallID: block.ToolUseID,
					Content:    contentJSON,
				})
			}
		}

		if len(toolCalls) > 0 {
			content := json.RawMessage("null")
			if len(textParts) > 0 {
				combined := ""
				for _, p := range textParts {
					combined += p
				}
				contentJSON, _ := json.Marshal(combined)
				content = contentJSON
			}
			messages = append(messages, OAIMessage{
				Role:      "assistant",
				Content:   content,
				ToolCalls: toolCalls,
			})
		} else if len(toolResults) > 0 {
			messages = append(messages, toolResults...)
		} else if len(imageParts) > 0 || len(textParts) > 0 {
			parts := []interface{}{}
			for _, text := range textParts {
				parts = append(parts, map[string]interface{}{"type": "text", "text": text})
			}
			parts = append(parts, imageParts...)

			if len(imageParts) > 0 {
				contentJSON, _ := json.Marshal(parts)
				messages = append(messages, OAIMessage{Role: msg.Role, Content: contentJSON})
			} else {
				combined := ""
				for _, p := range textParts {
					combined += p
				}
				contentJSON, _ := json.Marshal(combined)
				messages = append(messages, OAIMessage{Role: msg.Role, Content: contentJSON})
			}
		}
	}

	maxTokens := body.MaxTokens
	if maxTokens == 0 {
		maxTokens = 4096
	}

	req := &OAIRequest{
		Model:     mapModel(body.Model),
		Messages:  messages,
		MaxTokens: maxTokens,
	}

	if len(body.Tools) > 0 {
		oaiTools := make([]OAITool, len(body.Tools))
		for i, tool := range body.Tools {
			oaiTools[i] = OAITool{
				Type: "function",
				Function: OAIToolFunction{
					Name:        tool.Name,
					Description: tool.Description,
					Parameters:  tool.InputSchema,
				},
			}
		}
		req.Tools = oaiTools
	}

	if body.Temperature != nil {
		req.Temperature = body.Temperature
	}
	if body.TopP != nil {
		req.TopP = body.TopP
	}
	if len(body.StopSequences) > 0 {
		req.Stop = body.StopSequences
	}
	if body.Stream {
		req.Stream = true
	}

	return req, nil
}

// TranslateResponse converts an OpenAI Chat Completions response to Anthropic format.
func TranslateResponse(oaiResp *OAIResponse, requestModel string) *AnthropicResponse {
	if len(oaiResp.Choices) == 0 {
		return &AnthropicResponse{
			ID: getOrDefault(oaiResp.ID, "msg_proxy_error"), Type: "message", Role: "assistant",
			Content: []ContentBlock{{Type: "text", Text: "No response from model"}},
			Model: requestModel, StopReason: "end_turn",
		}
	}

	choice := oaiResp.Choices[0]
	msg := choice.Message
	content := []ContentBlock{}
	hasToolCalls := len(msg.ToolCalls) > 0

	// Map reasoning_content → thinking block
	if msg.ReasoningContent != "" {
		content = append(content, ContentBlock{Type: "thinking", Text: msg.ReasoningContent})
	}

	if len(msg.Content) > 0 && !hasToolCalls {
		var contentStr string
		if err := json.Unmarshal(msg.Content, &contentStr); err == nil && contentStr != "" {
			content = append(content, ContentBlock{Type: "text", Text: contentStr})
		}
	}

	if hasToolCalls {
		for _, tc := range msg.ToolCalls {
			input := json.RawMessage(tc.Function.Arguments)
			var testParse interface{}
			if err := json.Unmarshal([]byte(tc.Function.Arguments), &testParse); err != nil {
				rawObj := map[string]string{"raw": tc.Function.Arguments}
				input, _ = json.Marshal(rawObj)
			}
			content = append(content, ContentBlock{Type: "tool_use", ID: tc.ID, Name: tc.Function.Name, Input: input})
		}
	}

	if len(content) == 0 {
		content = append(content, ContentBlock{Type: "text", Text: ""})
	}

	stopReason := "end_turn"
	switch choice.FinishReason {
	case "tool_calls", "function_call":
		stopReason = "tool_use"
	case "length":
		stopReason = "max_tokens"
	case "stop":
		if hasToolCalls {
			stopReason = "tool_use"
		}
	}

	usage := AnthropicUsage{}
	if oaiResp.Usage != nil {
		usage.InputTokens = oaiResp.Usage.PromptTokens
		usage.OutputTokens = oaiResp.Usage.CompletionTokens
	}

	id := oaiResp.ID
	if id == "" {
		id = fmt.Sprintf("msg_%d", time.Now().UnixNano()/1000000)
	}

	return &AnthropicResponse{
		ID: id, Type: "message", Role: "assistant",
		Content: content, Model: requestModel, StopReason: stopReason, Usage: usage,
	}
}

// TranslateModelList converts an OpenAI model list response to Anthropic format.
func TranslateModelList(oaiList *OAIModelList) *AnthropicModelList {
	models := make([]AnthropicModel, len(oaiList.Data))
	for i, m := range oaiList.Data {
		createdAt := ""
		if m.Created > 0 {
			createdAt = time.Unix(m.Created, 0).UTC().Format(time.RFC3339)
		}
		models[i] = AnthropicModel{
			ID:          m.ID,
			Type:        "model",
			DisplayName: m.ID,
			CreatedAt:   createdAt,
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

func getOrDefault(val, def string) string {
	if val == "" {
		return def
	}
	return val
}

func escapeJSON(s string) string {
	b, _ := json.Marshal(s)
	if len(b) >= 2 {
		return string(b[1 : len(b)-1])
	}
	return string(b)
}
