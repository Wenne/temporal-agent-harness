package models

var deepseekContextWindow = 128000

var deepseekProfile = ModelProfile{
	Provider:        "deepseek",
	AgentsFileNames: []string{"AGENTS.override.md", "AGENTS.md"},
	ContextWindow:   &deepseekContextWindow,
}
