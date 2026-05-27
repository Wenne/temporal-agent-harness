package llm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDetectProviderFromModelDeepSeek(t *testing.T) {
	assert.Equal(t, "deepseek", detectProviderFromModel("deepseek-v4-flash"))
	assert.Equal(t, "deepseek", detectProviderFromModel("deepseek-chat"))
}

func TestNewLLMClientDeepSeek(t *testing.T) {
	client, err := NewLLMClient("deepseek")
	require.NoError(t, err)
	_, ok := client.(*DeepSeekClient)
	assert.True(t, ok)
}

func TestNewLLMClientUnsupportedMentionsDeepSeek(t *testing.T) {
	_, err := NewLLMClient("unknown")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "deepseek")
}
