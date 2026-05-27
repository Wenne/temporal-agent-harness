package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/mfateev/temporal-agent-harness/internal/models"
	"github.com/mfateev/temporal-agent-harness/internal/tools"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDeepSeekCallUsesChatCompletions(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/chat/completions", r.URL.Path)
		assert.Equal(t, "Bearer test-key", r.Header.Get("Authorization"))

		var payload map[string]interface{}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
		assert.Equal(t, "deepseek-v4-flash", payload["model"])
		assert.Equal(t, false, payload["stream"])
		assert.NotContains(t, payload, "previous_response_id")
		assert.NotContains(t, payload, "input")

		messages, ok := payload["messages"].([]interface{})
		require.True(t, ok)
		require.Len(t, messages, 2)
		first, ok := messages[0].(map[string]interface{})
		require.True(t, ok)
		assert.Equal(t, "system", first["role"])
		second, ok := messages[1].(map[string]interface{})
		require.True(t, ok)
		assert.Equal(t, "user", second["role"])

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"id":"chatcmpl-1",
			"choices":[{"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5,"prompt_tokens_details":{"cached_tokens":1}}
		}`))
	}))
	defer server.Close()

	client := newDeepSeekClient("test-key", server.URL, server.Client())
	resp, err := client.Call(context.Background(), LLMRequest{
		History: []models.ConversationItem{{Type: models.ItemTypeUserMessage, Content: "hi"}},
		ModelConfig: models.ModelConfig{
			Provider:    "deepseek",
			Model:       "deepseek-v4-flash",
			Temperature: 0.3,
			MaxTokens:   128,
		},
		BaseInstructions:      "base",
		DeveloperInstructions: "developer",
		PreviousResponseID:    "resp_ignored",
	})

	require.NoError(t, err)
	require.Len(t, resp.Items, 1)
	assert.Equal(t, models.ItemTypeAssistantMessage, resp.Items[0].Type)
	assert.Equal(t, "hello", resp.Items[0].Content)
	assert.Equal(t, 3, resp.TokenUsage.PromptTokens)
	assert.Equal(t, 2, resp.TokenUsage.CompletionTokens)
	assert.Equal(t, 5, resp.TokenUsage.TotalTokens)
	assert.Equal(t, 1, resp.TokenUsage.CachedTokens)
}

func TestDeepSeekCallSendsToolsAndParsesToolCalls(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]interface{}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
		assert.Equal(t, "auto", payload["tool_choice"])

		toolDefs, ok := payload["tools"].([]interface{})
		require.True(t, ok)
		require.Len(t, toolDefs, 1)

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"choices":[{"message":{"role":"assistant","reasoning_content":"I should inspect files","tool_calls":[{"id":"call_1","type":"function","function":{"name":"shell","arguments":"{\"command\":\"ls\"}"}}]},"finish_reason":"tool_calls"}],
			"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}
		}`))
	}))
	defer server.Close()

	client := newDeepSeekClient("test-key", server.URL, server.Client())
	resp, err := client.Call(context.Background(), LLMRequest{
		History:     []models.ConversationItem{{Type: models.ItemTypeUserMessage, Content: "list"}},
		ModelConfig: models.ModelConfig{Provider: "deepseek", Model: "deepseek-v4-flash"},
		ToolSpecs: []tools.ToolSpec{{
			Name:        "shell",
			Description: "run shell",
			Parameters:  []tools.ToolParameter{{Name: "command", Type: "string", Required: true}},
		}},
	})

	require.NoError(t, err)
	assert.Equal(t, models.FinishReasonToolCalls, resp.FinishReason)
	require.Len(t, resp.Items, 1)
	assert.Equal(t, models.ItemTypeFunctionCall, resp.Items[0].Type)
	assert.Equal(t, "call_1", resp.Items[0].CallID)
	assert.Equal(t, "shell", resp.Items[0].Name)
	assert.Equal(t, `{"command":"ls"}`, resp.Items[0].Arguments)
	assert.Equal(t, "I should inspect files", resp.Items[0].ReasoningContent)
}

func TestDeepSeekCallClassifiesHTTPStatus(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "bad key", http.StatusUnauthorized)
	}))
	defer server.Close()

	client := newDeepSeekClient("bad-key", server.URL, server.Client())
	_, err := client.Call(context.Background(), LLMRequest{
		History:     []models.ConversationItem{{Type: models.ItemTypeUserMessage, Content: "hi"}},
		ModelConfig: models.ModelConfig{Provider: "deepseek", Model: "deepseek-v4-flash"},
	})

	require.Error(t, err)
	activityErr, ok := err.(*models.ActivityError)
	require.True(t, ok)
	assert.False(t, activityErr.Retryable)
}

func TestDeepSeekBuildMessagesIncludesToolOutputs(t *testing.T) {
	client := newDeepSeekClient("test-key", "https://example.com", nil)
	messages, err := client.buildMessages(LLMRequest{
		History: []models.ConversationItem{
			{Type: models.ItemTypeFunctionCall, CallID: "call_1", Name: "shell", Arguments: `{"command":"ls"}`, ReasoningContent: "I should inspect files"},
			{Type: models.ItemTypeFunctionCallOutput, CallID: "call_1", Output: &models.FunctionCallOutputPayload{Content: "file.go"}},
		},
	})

	require.NoError(t, err)
	require.Len(t, messages, 2)
	assert.Equal(t, "assistant", messages[0].Role)
	assert.Equal(t, "I should inspect files", messages[0].ReasoningContent)
	require.Len(t, messages[0].ToolCalls, 1)
	assert.Equal(t, "call_1", messages[0].ToolCalls[0].ID)
	assert.Equal(t, "tool", messages[1].Role)
	assert.Equal(t, "call_1", messages[1].ToolCallID)
	assert.Equal(t, "file.go", messages[1].Content)
}

func TestDeepSeekBuildMessagesMergesAssistantWithFollowingToolCalls(t *testing.T) {
	client := newDeepSeekClient("test-key", "https://example.com", nil)
	messages, err := client.buildMessages(LLMRequest{
		History: []models.ConversationItem{
			{Type: models.ItemTypeAssistantMessage, Content: "", ReasoningContent: "I need a shell command"},
			{Type: models.ItemTypeFunctionCall, CallID: "call_1", Name: "shell", Arguments: `{"command":"pwd"}`},
			{Type: models.ItemTypeFunctionCall, CallID: "call_2", Name: "list_dir", Arguments: `{"path":"."}`},
		},
	})

	require.NoError(t, err)
	require.Len(t, messages, 1)
	assert.Equal(t, "assistant", messages[0].Role)
	assert.Equal(t, "I need a shell command", messages[0].ReasoningContent)
	require.Len(t, messages[0].ToolCalls, 2)
	assert.Equal(t, "call_1", messages[0].ToolCalls[0].ID)
	assert.Equal(t, "call_2", messages[0].ToolCalls[1].ID)
}
