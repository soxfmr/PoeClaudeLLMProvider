# Poe Provider for LiteLLM

A custom LiteLLM provider that enables **extended thinking** and **function calling** for messages between Claude Code CLI and Poe's Claude (Haiku / Claude / Opus) models.

## 🌟 Key Features

### 1. **Extended Thinking Support**
- Automatically converts Claude Code's `thinking` parameter to Poe's `thinking_budget`
- Enables Claude to use extended reasoning before responding
- Works seamlessly with Claude Code CLI

### 2. Function Calling Support
- Automatically transforms Claude Code's `tool_result` / `tool_use` parameter to / from Poe's function calling in the OpenAI-compatible format

### 3. Cache Support

- Caches the original Poe's messages in Redis to reduce the usage of input tokens

## 📦 Quick Start

### 1. Setup File Structure

```
.
├── build
│   ├── docker-compose.yml
│   ├── Dockerfile.litellm
│   ├── env.example
│   └── litellm_config.yaml
├── README.md
└── src
    ├── __init__.py
    └── poe_provider.py
```

### 2. Configure Environment

```bash
# cd build
# cp env.example .env
# vim .env

LITELLM_MASTER_KEY=<random_master_key>
LITELLM_SALT_KEY=<random_salt_key>
UI_USERNAME=<username_for_litellm_ui>
UI_PASSWORD=<password_for_litellm>
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_DB=postgres
DATABASE_URL=postgresql://${POSTGRES_USER}:${POSTGRES_PASSWORD}@db:5432/${POSTGRES_DB}
REDIS_PASSWORD=<redis-password>
POE_REDIS_URL=redis://:${REDIS_PASSWORD}@redis:6379/0
POE_API_KEY=<your_poe_api_key>
```

### 3. Start LiteLLM

```bash
docker-compose run -f build/docker-compose.yml --build
```

## 🚀 Model Configuration

### Basic Configuration

```yaml
# cd build
# vim litellm_config.yaml

model_list:
  - model_name: poe-claude-sonnet-4-5
    litellm_params:
      model: poe/Claude-Sonnet-4.5
      api_key: os.environ/POE_API_KEY
      api_base: "https://api.poe.com/bot/"
      allowed_openai_params: ["thinking"]
      bot_name: "Claude-Sonnet-4.5"
    model_info:
      input_cost_per_token: 0.00000255
      output_cost_per_token: 0.00001275
      supports_reasoning: true
model_list:
  - model_name: poe-claude-haiku-4-5
    litellm_params:
      model: poe/Claude-Haiku-4.5
      api_key: os.environ/POE_API_KEY
      allowed_openai_params: ["thinking"]
      bot_name: "Claude-Haiku-4.5"
    model_info:
      input_cost_per_token: 0.00000085
      output_cost_per_token: 0.00000425
      supports_reasoning: true
```

> A model name prefixed with `poe` will be processed by this provider.

### Configuration Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | string | required | Poe model (e.g., `poe/Claude-Sonnet-4.5`) |
| `api_key` | string | required | Your Poe API key |
| `api_base` | string | auto     | The Poe's fastapi_poe URL, the default value is `https://api.poe.com/bot/` |
| `bot_name` | string | auto     | Override Poe bot name, for debugging purposes                |

## 💡 Usage Examples

### With Claude Code CLI

```bash
$ vim ~/.claude/settings.json
{
  "model": "poe-claude-sonnet-4-5",
  "env": {
    "ANTHROPIC_BASE_URL": "https://localhost:4000",
    "ANTHROPIC_AUTH_TOKEN": "YOUR-KEY-FROM-LITELLM",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "poe-claude-sonnet-4-5",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL":  "poe-claude-haiku-4-5"
  }
}

$ claude
```

### Via API

```bash
# Non-streaming
curl -X POST 'http://localhost:4000/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "poe-claude-sonnet-4-5",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# Streaming
curl -X POST 'http://localhost:4000/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "poe-claude-sonnet-4-5",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

### With Extended Thinking

Extended thinking is automatically enabled when Claude Code requests it. You can also enable it manually:

```python
import litellm

response = litellm.completion(
    model="poe/Claude-Sonnet-4.5",
    messages=[{"role": "user", "content": "Complex problem..."}],
    thinking={"type": "enabled", "budget_tokens": 10000}
)
```

## 🔧 Troubleshooting

### Issue: "Missing Poe api_key" error

**Solution:** Make sure your environment variable is set:

```bash
export POE_API_KEY="your_key_here"
```

Or use direct value in config (not recommended for production):
```yaml
api_key: "your_poe_api_key_here"
```

### Issue: Provider not registered

**Solution:** Ensure file structure is correct:

```bash
# Verify files exist
ls -la /app/custom_providers/
# Should show: __init__.py, poe_provider.py

# Check PYTHONPATH
echo $PYTHONPATH

# Add current directory if needed
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## 🏗️ Architecture

```
┌─────────────────┐
│  Claude Code    │
│      CLI        │
└────────┬────────┘
         │ thinking: {budget_tokens: 10000}
         ↓
┌─────────────────┐
│   LiteLLM       │
│     Proxy       │
└────────┬────────┘
         │ optional_params.thinking
         ↓
┌─────────────────┐
│  Poe Provider   │
│  (This Code)    │
├─────────────────┤
│ • Convert       │
│   thinking →    │
│   budget        │
│ • Convert       │
│   tool use →    │
│   function call │
│ • Stream from   │
│   Poe API       │
└────────┬────────┘
         │ thinking_budget: 10000
         ↓
┌─────────────────┐
│   Poe API       │
│ (Claude Models) │
└─────────────────┘
```

## 🤝 Contributing

Found a bug? Have a feature request? Please open an issue!

Common improvements:
- Performance optimizations
- Support for more Poe models

## 📄 License

MIT License - feel free to use and modify!

## 🙏 Acknowledgments

- [LiteLLM](https://github.com/BerriAI/litellm) for the amazing proxy framework
- [Poe](https://poe.com) for providing access to Claude models
- [Anthropic](https://anthropic.com) for Claude and extended thinking features

## 📕 References

- [Anthropic Claude Messages API](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages.html)
- [Messages - Claude Docs](https://docs.claude.com/en/api/messages)
- [litellm/litellm/llms/openai/openai.py](https://github.com/BerriAI/litellm/blob/main/litellm/llms/openai/openai.py)



---

**Made with ❤️ for the Claude Code community**
