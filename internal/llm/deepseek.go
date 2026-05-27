package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"

	"github.com/mfateev/temporal-agent-harness/internal/models"
	"github.com/mfateev/temporal-agent-harness/internal/tools"
)

const defaultDeepSeekBaseURL = "https://api.deepseek.com"

// DeepSeekClient implements LLMClient using DeepSeek's OpenAI-compatible Chat Completions API.
type DeepSeekClient struct {
	apiKey     string
	baseURL    string
	httpClient *http.Client
}

// NewDeepSeekClient creates a DeepSeek client.
func NewDeepSeekClient() *DeepSeekClient {
	apiKey := os.Getenv("DEEPSEEK_API_KEY")
	baseURL := os.Getenv("DEEPSEEK_BASE_URL")
	if baseURL == "" {
		baseURL = defaultDeepSeekBaseURL
	}
	return newDeepSeekClient(apiKey, baseURL, http.DefaultClient)
}

func newDeepSeekClient(apiKey, baseURL string, httpClient *http.Client) *DeepSeekClient {
	if httpClient == nil {
		httpClient = http.DefaultClient
	}
	return &DeepSeekClient{
		apiKey:     apiKey,
		baseURL:    strings.TrimRight(baseURL, "/"),
		httpClient: httpClient,
	}
}

type deepSeekChatRequest struct {
	Model       string            `json:"model"`
	Messages    []deepSeekMessage `json:"messages"`
	Temperature *float64          `json:"temperature,omitempty"`
	MaxTokens   int               `json:"max_tokens,omitempty"`
	Tools       []deepSeekTool    `json:"tools,omitempty"`
	ToolChoice  string            `json:"tool_choice,omitempty"`
	Stream      bool              `json:"stream"`
}

type deepSeekMessage struct {
	Role             string             `json:"role"`
	Content          string             `json:"content,omitempty"`
	ReasoningContent string             `json:"reasoning_content,omitempty"`
	ToolCalls        []deepSeekToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string             `json:"tool_call_id,omitempty"`
}

type deepSeekTool struct {
	Type     string               `json:"type"`
	Function deepSeekToolFunction `json:"function"`
}

type deepSeekToolFunction struct {
	Name        string                 `json:"name"`
	Description string                 `json:"description,omitempty"`
	Parameters  map[string]interface{} `json:"parameters"`
}

type deepSeekToolCall struct {
	ID       string                   `json:"id"`
	Type     string                   `json:"type"`
	Function deepSeekToolCallFunction `json:"function"`
}

type deepSeekToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type deepSeekChatResponse struct {
	ID      string           `json:"id"`
	Choices []deepSeekChoice `json:"choices"`
	Usage   deepSeekUsage    `json:"usage"`
}

type deepSeekChoice struct {
	Message      deepSeekMessage `json:"message"`
	FinishReason string          `json:"finish_reason"`
}

type deepSeekUsage struct {
	PromptTokens            int                  `json:"prompt_tokens"`
	CompletionTokens        int                  `json:"completion_tokens"`
	TotalTokens             int                  `json:"total_tokens"`
	PromptTokensDetails     deepSeekTokenDetails `json:"prompt_tokens_details"`
	CompletionTokensDetails deepSeekTokenDetails `json:"completion_tokens_details"`
}

type deepSeekTokenDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

type deepSeekAPIError struct {
	statusCode int
	body       string
}

func (e deepSeekAPIError) Error() string {
	if e.body == "" {
		return fmt.Sprintf("DeepSeek API error: status %d", e.statusCode)
	}
	return fmt.Sprintf("DeepSeek API error: status %d: %s", e.statusCode, e.body)
}

// Call sends a non-streaming request to DeepSeek Chat Completions.
func (c *DeepSeekClient) Call(ctx context.Context, request LLMRequest) (LLMResponse, error) {
	messages, err := c.buildMessages(request)
	if err != nil {
		return LLMResponse{}, fmt.Errorf("failed to build DeepSeek messages: %w", err)
	}

	payload := deepSeekChatRequest{
		Model:    request.ModelConfig.Model,
		Messages: messages,
		Stream:   false,
	}
	if request.ModelConfig.Temperature > 0 {
		temperature := request.ModelConfig.Temperature
		payload.Temperature = &temperature
	}
	if request.ModelConfig.MaxTokens > 0 {
		payload.MaxTokens = request.ModelConfig.MaxTokens
	}
	if len(request.ToolSpecs) > 0 {
		payload.Tools = c.buildToolDefinitions(request.ToolSpecs)
		payload.ToolChoice = "auto"
	}

	body, err := json.Marshal(payload)
	if err != nil {
		return LLMResponse{}, fmt.Errorf("failed to marshal DeepSeek request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint("chat/completions"), bytes.NewReader(body))
	if err != nil {
		return LLMResponse{}, fmt.Errorf("failed to create DeepSeek request: %w", err)
	}
	httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)
	httpReq.Header.Set("Content-Type", "application/json")

	httpResp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return LLMResponse{}, models.NewTransientError(fmt.Sprintf("DeepSeek API error: %v", err))
	}
	defer httpResp.Body.Close()

	respBody, err := io.ReadAll(httpResp.Body)
	if err != nil {
		return LLMResponse{}, models.NewTransientError(fmt.Sprintf("failed to read DeepSeek response: %v", err))
	}
	if httpResp.StatusCode < 200 || httpResp.StatusCode >= 300 {
		apiErr := deepSeekAPIError{statusCode: httpResp.StatusCode, body: string(respBody)}
		return LLMResponse{}, classifyDeepSeekError(apiErr)
	}

	var chatResp deepSeekChatResponse
	if err := json.Unmarshal(respBody, &chatResp); err != nil {
		return LLMResponse{}, fmt.Errorf("failed to decode DeepSeek response: %w", err)
	}

	items, finishReason := c.parseResponse(chatResp)
	return LLMResponse{
		Items:        items,
		FinishReason: finishReason,
		TokenUsage: models.TokenUsage{
			PromptTokens:     chatResp.Usage.PromptTokens,
			CompletionTokens: chatResp.Usage.CompletionTokens,
			TotalTokens:      chatResp.Usage.TotalTokens,
			CachedTokens:     chatResp.Usage.PromptTokensDetails.CachedTokens,
		},
	}, nil
}

func (c *DeepSeekClient) endpoint(path string) string {
	return c.baseURL + "/" + strings.TrimLeft(path, "/")
}

func (c *DeepSeekClient) buildMessages(request LLMRequest) ([]deepSeekMessage, error) {
	messages := make([]deepSeekMessage, 0, len(request.History)+1)
	if instructions := c.buildInstructions(request); instructions != "" {
		messages = append(messages, deepSeekMessage{Role: "system", Content: instructions})
	}

	for i := 0; i < len(request.History); i++ {
		item := request.History[i]
		switch item.Type {
		case models.ItemTypeUserMessage:
			messages = append(messages, deepSeekMessage{Role: "user", Content: item.Content})
		case models.ItemTypeAssistantMessage:
			message := deepSeekMessage{
				Role:             "assistant",
				Content:          item.Content,
				ReasoningContent: item.ReasoningContent,
			}
			for i+1 < len(request.History) && request.History[i+1].Type == models.ItemTypeFunctionCall {
				i++
				call := request.History[i]
				if message.ReasoningContent == "" {
					message.ReasoningContent = call.ReasoningContent
				}
				message.ToolCalls = append(message.ToolCalls, toDeepSeekToolCall(call))
			}
			if message.Content != "" || message.ReasoningContent != "" || len(message.ToolCalls) > 0 {
				messages = append(messages, message)
			}
		case models.ItemTypeFunctionCall:
			message := deepSeekMessage{Role: "assistant", ReasoningContent: item.ReasoningContent}
			for i < len(request.History) && request.History[i].Type == models.ItemTypeFunctionCall {
				call := request.History[i]
				if message.ReasoningContent == "" {
					message.ReasoningContent = call.ReasoningContent
				}
				message.ToolCalls = append(message.ToolCalls, toDeepSeekToolCall(call))
				i++
			}
			i--
			messages = append(messages, message)
		case models.ItemTypeFunctionCallOutput:
			content := ""
			if item.Output != nil {
				content = item.Output.Content
			}
			messages = append(messages, deepSeekMessage{Role: "tool", ToolCallID: item.CallID, Content: content})
		case models.ItemTypeModelSwitch:
			messages = append(messages, deepSeekMessage{Role: "system", Content: item.Content})
		case models.ItemTypeCompaction, models.ItemTypeTurnStarted, models.ItemTypeTurnComplete, models.ItemTypeWebSearchCall:
			// Skip internal/non-chat markers.
		}
	}

	return messages, nil
}

func toDeepSeekToolCall(item models.ConversationItem) deepSeekToolCall {
	return deepSeekToolCall{
		ID:   item.CallID,
		Type: "function",
		Function: deepSeekToolCallFunction{
			Name:      item.Name,
			Arguments: item.Arguments,
		},
	}
}

func (c *DeepSeekClient) buildInstructions(request LLMRequest) string {
	parts := make([]string, 0, 3)
	if request.BaseInstructions != "" {
		parts = append(parts, request.BaseInstructions)
	}
	if request.UserInstructions != "" {
		parts = append(parts, request.UserInstructions)
	}
	if request.DeveloperInstructions != "" {
		parts = append(parts, "[Developer Instructions]\n"+request.DeveloperInstructions)
	}
	return strings.Join(parts, "\n\n")
}

func (c *DeepSeekClient) buildToolDefinitions(specs []tools.ToolSpec) []deepSeekTool {
	toolDefs := make([]deepSeekTool, 0, len(specs))
	for _, spec := range specs {
		toolDefs = append(toolDefs, deepSeekTool{
			Type: "function",
			Function: deepSeekToolFunction{
				Name:        spec.Name,
				Description: spec.Description,
				Parameters:  buildJSONSchema(spec),
			},
		})
	}
	return toolDefs
}

func buildJSONSchema(spec tools.ToolSpec) map[string]interface{} {
	if spec.RawJSONSchema != nil {
		return spec.RawJSONSchema
	}

	properties := make(map[string]interface{})
	required := make([]string, 0)
	for _, p := range spec.Parameters {
		prop := map[string]interface{}{
			"type":        p.Type,
			"description": p.Description,
		}
		if p.Items != nil {
			prop["items"] = p.Items
		}
		properties[p.Name] = prop
		if p.Required {
			required = append(required, p.Name)
		}
	}

	return map[string]interface{}{
		"type":       "object",
		"properties": properties,
		"required":   required,
	}
}

func (c *DeepSeekClient) parseResponse(resp deepSeekChatResponse) ([]models.ConversationItem, models.FinishReason) {
	if len(resp.Choices) == 0 {
		return []models.ConversationItem{{Type: models.ItemTypeAssistantMessage}}, models.FinishReasonStop
	}

	choice := resp.Choices[0]
	items := make([]models.ConversationItem, 0, len(choice.Message.ToolCalls)+1)
	reasoningContent := choice.Message.ReasoningContent
	if choice.Message.Content != "" {
		items = append(items, models.ConversationItem{
			Type:             models.ItemTypeAssistantMessage,
			Content:          choice.Message.Content,
			ReasoningContent: reasoningContent,
		})
	}
	for i, call := range choice.Message.ToolCalls {
		item := models.ConversationItem{
			Type:      models.ItemTypeFunctionCall,
			CallID:    call.ID,
			Name:      call.Function.Name,
			Arguments: call.Function.Arguments,
		}
		if i == 0 {
			item.ReasoningContent = reasoningContent
		}
		items = append(items, item)
	}
	if len(items) == 0 {
		items = append(items, models.ConversationItem{Type: models.ItemTypeAssistantMessage})
	}

	finishReason := models.FinishReasonStop
	switch choice.FinishReason {
	case "tool_calls":
		finishReason = models.FinishReasonToolCalls
	case "length":
		finishReason = models.FinishReasonLength
	case "content_filter":
		finishReason = models.FinishReasonContentFilter
	}
	return items, finishReason
}

// Compact performs local compaction via DeepSeek summarization.
func (c *DeepSeekClient) Compact(ctx context.Context, request CompactRequest) (CompactResponse, error) {
	historyWithPrompt := make([]models.ConversationItem, len(request.Input))
	copy(historyWithPrompt, request.Input)
	historyWithPrompt = append(historyWithPrompt, models.ConversationItem{
		Type:    models.ItemTypeUserMessage,
		Content: compactionPrompt,
	})

	resp, err := c.Call(ctx, LLMRequest{
		History: historyWithPrompt,
		ModelConfig: models.ModelConfig{
			Provider:      "deepseek",
			Model:         request.Model,
			MaxTokens:     4096,
			ContextWindow: 128000,
		},
		BaseInstructions: request.Instructions,
	})
	if err != nil {
		return CompactResponse{}, fmt.Errorf("compaction LLM call failed: %w", err)
	}

	summary := extractLastAssistantMessage(resp.Items)
	if summary == "" {
		return CompactResponse{}, fmt.Errorf("compaction produced empty summary")
	}

	recentItems := collectRecentUserMessages(request.Input, 20_000)
	return CompactResponse{Items: buildCompactedHistory(summary, recentItems), TokenUsage: resp.TokenUsage}, nil
}

func classifyDeepSeekError(err deepSeekAPIError) error {
	errMsg := strings.ToLower(err.Error())
	if strings.Contains(errMsg, "context_length") || strings.Contains(errMsg, "maximum context length") || strings.Contains(errMsg, "too many tokens") {
		return models.NewContextOverflowError(err.Error())
	}
	if strings.Contains(errMsg, "rate_limit") || strings.Contains(errMsg, "rate limit") {
		return models.NewAPILimitError(err.Error())
	}
	return classifyByStatusCode(err.statusCode, err)
}
