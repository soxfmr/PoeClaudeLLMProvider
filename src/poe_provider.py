# custom_providers/poe_provider.py
"""
Poe Provider for LiteLLM - Extended Thinking + Tool Calling Support

This custom provider enables Claude Code CLI to work with Poe's models by:
1. Converting thinking parameters to Poe's format
2. Extracting and injecting tool schemas into prompts
3. Parsing text responses to extract tool calls
4. Converting tool calls to proper Anthropic format
5. Caching conversation history in Redis to maintain context
6. Handling mixed text/JSON responses from the model

ARCHITECTURE:
┌─────────────────┐
│  Claude Code    │ Sends: messages + tools + thinking
│      CLI        │ Expects: content blocks with tool_use
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│  LiteLLM Proxy  │ Routes to custom provider
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│  Poe Provider   │ 1. Extract tools from optional_params
│  (This Code)    │ 2. Inject tool schemas into system prompt
├─────────────────┤ 3. Get cached conversation from Redis
│ • Tool Parsing  │ 4. Send to Poe API (text-based)
│ • Prompt Inject │ 5. Parse response for tool calls
│ • Response Parse│ 6. Convert to tool_use blocks
│ • Redis Cache   │ 7. Cache original messages
│ • Context Mgmt  │ 8. Return proper Anthropic format
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│   Poe API       │ Text-based API (no native tool support)
│ (Claude Models) │ Returns: text that may contain JSON
└─────────────────┘

CONFIGURATION:
model_list:
  - model_name: poe-claude-sonnet
    litellm_params:
      model: poe/Claude-Sonnet-4.5
      api_key: os.environ/POE_API_KEY
      redis_url: redis://localhost:6379  # For conversation caching
      filter_thinking: true
      use_llm_detection: false
"""

import asyncio
import time
import json
import os
import re
import hashlib
from typing import Any, Dict, List, Optional, AsyncIterator, Iterator, Tuple
from dataclasses import dataclass

import litellm
from litellm import CustomLLM, token_counter
from litellm.types.utils import ModelResponse, Choices, Message, Usage, GenericStreamingChunk
import fastapi_poe as fp  # pip install fastapi-poe

# Redis for conversation caching
try:
    import redis.asyncio as redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    print("⚠️ redis not installed. Install with: pip install redis")


class CustomLLMError(Exception):
    """Custom exception for LiteLLM to surface 4xx/5xx errors properly."""
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@dataclass
class ToolSchema:
    """Compressed tool schema for prompt injection."""
    name: str
    type: str
    parameters: Dict[str, Any]
    required: List[str]


@dataclass
class ToolCall:
    """Parsed tool call from model response."""
    id: str
    name: str
    input: Dict[str, Any]


class ConversationCache:
    """Redis-based conversation cache to maintain original message context."""
    
    def __init__(self, redis_url: Optional[str] = None):
        self.redis_url = redis_url
        self.redis_client: Optional[redis.Redis] = None
        self.enabled = REDIS_AVAILABLE and redis_url is not None
    
    async def connect(self):
        """Establish Redis connection."""
        if not self.enabled:
            return
        try:
            self.redis_client = await redis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True
            )
            await self.redis_client.ping()
        except Exception as e:
            print(f"⚠️ Redis connection failed: {e}. Caching disabled.")
            self.enabled = False
    
    async def close(self):
        """Close Redis connection."""
        if self.redis_client:
            await self.redis_client.close()
    
    def _make_key(self, conversation_id: str) -> str:
        """Generate Redis key for conversation."""
        return f"poe_conv:{conversation_id}"
    
    async def get_messages(self, conversation_id: str) -> Optional[List[Dict[str, Any]]]:
        """Retrieve cached messages for a conversation."""
        if not self.enabled or not self.redis_client:
            return None
        
        try:
            key = self._make_key(conversation_id)
            data = await self.redis_client.get(key)
            if data:
                return json.loads(data)
        except Exception as e:
            print(f"⚠️ Redis get failed: {e}")
        return None
    
    async def set_messages(self, conversation_id: str, messages: List[Dict[str, Any]], ttl: int = 86400):
        """Cache messages for a conversation (default TTL: 24 hours)."""
        if not self.enabled or not self.redis_client:
            return
        
        try:
            key = self._make_key(conversation_id)
            await self.redis_client.setex(key, ttl, json.dumps(messages))
        except Exception as e:
            print(f"⚠️ Redis set failed: {e}")
    
    async def append_message(self, conversation_id: str, message: Dict[str, Any]):
        """Append a new message to cached conversation."""
        messages = await self.get_messages(conversation_id) or []
        messages.append(message)
        await self.set_messages(conversation_id, messages)


def _generate_conversation_id(
    messages: List[Dict[str, Any]],
    litellm_params: Optional[Dict[str, Any]] = None,
    optional_params: Optional[Dict[str, Any]] = None,
) -> str:
    """Generate a stable conversation identifier.

    Priority order:
    1. LiteLLM session identifiers passed via litellm_params/metadata
    2. Conversation/session identifiers in optional_params
    3. Message-level metadata (e.g., explicit conversation ids)
    4. Fallback to hashing the first user message (legacy behaviour)
    """

    def _normalize(value: Any) -> Optional[str]:
        if value is None:
            return None
        value_str = str(value).strip()
        return value_str or None

    if litellm_params:
        session_id = _normalize(litellm_params.get("litellm_session_id"))
        if session_id:
            return session_id

        metadata = litellm_params.get("metadata") or {}
        if isinstance(metadata, dict):
            for key in ("litellm_session_id", "session_id", "chat_id"):
                candidate = _normalize(metadata.get(key))
                if candidate:
                    return candidate

        proxy_request = litellm_params.get("proxy_server_request") or {}
        if isinstance(proxy_request, dict):
            for key in ("litellm_session_id", "session_id", "chat_id"):
                candidate = _normalize(proxy_request.get(key))
                if candidate:
                    return candidate

        preset_key = _normalize(litellm_params.get("preset_cache_key"))
        if preset_key:
            return preset_key

    if optional_params:
        for key in ("conversation_id", "session_id", "chat_id", "litellm_session_id"):
            candidate = _normalize(optional_params.get(key))
            if candidate:
                return candidate

        meta = optional_params.get("metadata") or {}
        if isinstance(meta, dict):
            for key in ("conversation_id", "session_id", "chat_id", "litellm_session_id"):
                candidate = _normalize(meta.get(key))
                if candidate:
                    return candidate

    for msg in messages:
        if isinstance(msg, dict):
            meta = msg.get("metadata")
            if isinstance(meta, dict):
                for key in ("conversation_id", "session_id", "chat_id", "litellm_session_id"):
                    candidate = _normalize(meta.get(key))
                    if candidate:
                        return candidate

            explicit_id = _normalize(msg.get("id"))
            if explicit_id:
                return explicit_id

    if not messages:
        return hashlib.md5(str(time.time()).encode()).hexdigest()

    for msg in messages:
        if msg.get("role") == "user":
            serialized = json.dumps(msg, default=str, sort_keys=True)
            return hashlib.md5(serialized.encode()).hexdigest()

    serialized_first = json.dumps(messages[0], default=str, sort_keys=True)
    return hashlib.md5(serialized_first.encode()).hexdigest()


def _extract_text(content: Any) -> str:
    """
    Extract text from various content formats.
    Handles: string, list of content blocks, Anthropic-style messages.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
                elif block.get("type") == "tool_result":
                    # Include tool results in context
                    parts.append(f"[Tool Result: {block.get('content', '')}]")
        if parts:
            return "\n".join(parts)
        return str(content)
    return str(content)


def _parse_tools_from_optional_params(tools: List[Dict[str, Any]]) -> List[ToolSchema]:
    """
    Parse tools from optional_params and create compressed schemas.
    
    Input: Full Anthropic tool definition with descriptions
    Output: Compressed schema without verbose descriptions
    """
    parsed_tools = []
    
    for tool in tools:
        if tool.get("type") != "function":
            continue
        
        func = tool.get("function", {})
        name = func.get("name", "")
        parameters = func.get("parameters", {})
        
        if not name:
            continue
        
        # Extract only essential parameter info (no descriptions)
        compressed_params = {
            "type": parameters.get("type", "object"),
            "properties": {}
        }
        
        props = parameters.get("properties", {})
        for prop_name, prop_def in props.items():
            compressed_params["properties"][prop_name] = {
                "type": prop_def.get("type", "string")
            }
            # Keep enum if present (important for validation)
            if "enum" in prop_def:
                compressed_params["properties"][prop_name]["enum"] = prop_def["enum"]
        
        parsed_tools.append(ToolSchema(
            name=name,
            type="function",
            parameters=compressed_params,
            required=parameters.get("required", [])
        ))
    
    return parsed_tools


def _create_tool_injection_prompt(tools: List[ToolSchema]) -> str:
    """
    Create a system prompt that injects tool schemas and instructs
    the model to output JSON function calls.
    """
    if not tools:
        return ""
    
    tools_json = [
        {
            "name": t.name,
            "type": t.type,
            "parameters": t.parameters,
            "required": t.required
        }
        for t in tools
    ]
    
    prompt = f"""# Available Tools

You have access to the following tools that can perform actions:

{json.dumps(tools_json, indent=2)}

# Response Format

When you need to use a tool, respond with a JSON object in this EXACT format:

{{
  "type": "tool_use",
  "id": "call_<random_string>",
  "name": "<tool_name>",
  "input": {{
    "param1": "value1",
    "param2": "value2"
  }}
}}

CRITICAL RULES:
1. If you need to use a tool, output ONLY the JSON object, nothing else
2. You can output multiple tool calls by using multiple JSON objects separated by newlines
3. If you want to respond with text AND use a tool, output the text first, then the JSON on a new line
4. Always use "type": "tool_use" (not "function_call" or "tool_call")
5. Generate unique IDs like "call_abc123" for each tool use
6. The "input" field must match the tool's parameter schema exactly

# Examples

Example 1 - Text only (no tools):
I'll help you with that. Here's my analysis...

Example 2 - Tool only:
{{"type": "tool_use", "id": "call_001", "name": "Write", "input": {{"file_path": "/path/to/file.txt", "content": "Hello"}}}}

Example 3 - Text then tool:
I'll create that file for you.
{{"type": "tool_use", "id": "call_002", "name": "Write", "input": {{"file_path": "/path/to/file.txt", "content": "Hello"}}}}

Example 4 - Multiple tools:
{{"type": "tool_use", "id": "call_003", "name": "Read", "input": {{"file_path": "/path/to/file.txt"}}}}
{{"type": "tool_use", "id": "call_004", "name": "Write", "input": {{"file_path": "/path/to/output.txt", "content": "Result"}}}}

---

"""
    return prompt


def _parse_tool_calls_from_text(text: str) -> Tuple[str, List[ToolCall]]:
    """
    Parse tool calls from mixed text/JSON response.
    
    Returns:
        (remaining_text, tool_calls) where remaining_text has tool JSON removed
    """
    tool_calls = []
    remaining_lines = []
    
    lines = text.split('\n')
    i = 0
    
    while i < len(lines):
        line = lines[i].strip()
        
        # Try to parse as JSON
        if line.startswith('{') and '"type"' in line and '"tool_use"' in line:
            try:
                # Try single-line JSON
                tool_data = json.loads(line)
                if tool_data.get("type") == "tool_use":
                    tool_calls.append(ToolCall(
                        id=tool_data.get("id", f"call_{int(time.time())}"),
                        name=tool_data.get("name", ""),
                        input=tool_data.get("input", {})
                    ))
                    i += 1
                    continue
            except json.JSONDecodeError:
                # Maybe multi-line JSON, try to accumulate
                json_lines = [line]
                i += 1
                brace_count = line.count('{') - line.count('}')
                
                while i < len(lines) and brace_count > 0:
                    json_lines.append(lines[i])
                    brace_count += lines[i].count('{') - lines[i].count('}')
                    i += 1
                
                try:
                    tool_data = json.loads('\n'.join(json_lines))
                    if tool_data.get("type") == "tool_use":
                        tool_calls.append(ToolCall(
                            id=tool_data.get("id", f"call_{int(time.time())}"),
                            name=tool_data.get("name", ""),
                            input=tool_data.get("input", {})
                        ))
                        continue
                except json.JSONDecodeError:
                    # Not valid JSON, treat as text
                    remaining_lines.extend(json_lines)
                    continue
        
        # Not a tool call, keep as text
        if line:  # Skip empty lines between tool calls
            remaining_lines.append(lines[i])
        i += 1
    
    remaining_text = '\n'.join(remaining_lines).strip()
    return remaining_text, tool_calls


def _create_anthropic_content_blocks(text: str, tool_calls: List[ToolCall]) -> List[Dict[str, Any]]:
    """
    Create Anthropic-style content blocks from text and tool calls.
    
    Format: [{"type": "text", "text": "..."}, {"type": "tool_use", "id": "...", "name": "...", "input": {...}}]
    """
    blocks = []
    
    # Add text block if there's any text
    if text:
        blocks.append({
            "type": "text",
            "text": text
        })
    
    # Add tool_use blocks
    for tool_call in tool_calls:
        blocks.append({
            "type": "tool_use",
            "id": tool_call.id,
            "name": tool_call.name,
            "input": tool_call.input
        })
    
    return blocks


def _extract_tool_results_from_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract tool_result blocks from client messages and format them for Poe.
    
    Claude Code CLI sends tool results as:
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "...", "content": "..."}]}
    
    We need to convert this to text for Poe.
    """
    poe_messages = []
    
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        
        # Check if content contains tool_result blocks
        if isinstance(content, list):
            text_parts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "tool_result":
                        tool_id = block.get("tool_use_id", "unknown")
                        result_content = block.get("content", "")
                        text_parts.append(f"[Tool Result for {tool_id}]: {result_content}")
                    elif block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
            content = "\n".join(text_parts)
        
        poe_messages.append({"role": role, "content": str(content)})
    
    return poe_messages


def _to_poe_messages(messages: List[Dict[str, Any]]) -> List[fp.ProtocolMessage]:
    """
    Convert OpenAI/Anthropic-style chat messages to Poe ProtocolMessage objects.
    Handles tool_result blocks from Claude Code CLI.
    """
    poe_msgs: List[fp.ProtocolMessage] = []
    
    for m in messages:
        role = m.get("role", "user")
        
        # Map assistant -> bot for Poe compatibility
        if role == "assistant":
            role = "bot"
        
        content = _extract_text(m.get("content", ""))
        poe_msgs.append(
            fp.ProtocolMessage(
                role=role,
                content=content,
                parameters={},
            )
        )
    return poe_msgs


def _apply_thinking_budget_if_any(
    poe_messages: List[fp.ProtocolMessage],
    budget_tokens: Optional[int],
) -> None:
    """Apply thinking_budget to the last user message."""
    if not budget_tokens or budget_tokens <= 0:
        return
    
    budget_tokens = min(int(budget_tokens), 32000)
    
    for i in range(len(poe_messages) - 1, -1, -1):
        if poe_messages[i].role == "user":
            new_params = dict(getattr(poe_messages[i], "parameters", {}) or {})
            new_params["thinking_budget"] = budget_tokens
            poe_messages[i] = fp.ProtocolMessage(
                role=poe_messages[i].role,
                content=poe_messages[i].content,
                parameters=new_params,
            )
            break


def _inject_tool_prompt_into_messages(
    messages: List[Dict[str, Any]],
    tool_prompt: str
) -> List[Dict[str, Any]]:
    """
    Inject tool schemas into the conversation.
    Adds a system message or prepends to first user message.
    """
    if not tool_prompt:
        return messages
    
    modified_messages = messages.copy()
    
    # Check if there's already a system message
    if modified_messages and modified_messages[0].get("role") == "system":
        # Append to existing system message
        modified_messages[0]["content"] = (
            str(modified_messages[0].get("content", "")) + "\n\n" + tool_prompt
        )
    else:
        # Prepend new system message
        modified_messages.insert(0, {
            "role": "system",
            "content": tool_prompt
        })
    
    return modified_messages


def _choose_bot_name(model: str, override_name: Optional[str]) -> str:
    """Figure out which Poe bot to call."""
    if override_name:
        return override_name
    if isinstance(model, str) and "/" in model:
        _, tail = model.split("/", 1)
        return tail
    return model


def _calculate_token_count(text: str, bot_name: str) -> int:
    """Use LiteLLM's token_counter with the bot name directly."""
    try:
        return token_counter(model=bot_name, text=text)
    except Exception:
        return max(1, len(text) // 4)


def _build_model_response(
    model: str,
    content: Any,
    prompt_tokens: int,
    completion_tokens: int,
    finish_reason: str = "stop",
) -> ModelResponse:
    """
    Manually construct a ModelResponse object.
    Content can be string or list of content blocks (for tool calls).
    """
    # Handle content blocks (for tool calls)
    if isinstance(content, list):
        message_content = content
    else:
        message_content = str(content)
    
    return ModelResponse(
        id=f"poe-{int(time.time())}",
        choices=[
            Choices(
                finish_reason=finish_reason,
                index=0,
                message=Message(
                    content=message_content,
                    role="assistant",
                ),
            )
        ],
        created=int(time.time()),
        model=model,
        object="chat.completion",
        system_fingerprint=None,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


class PoeLLM(CustomLLM):
    """
    Custom provider with full tool calling support and conversation caching.
    """
    
    def __init__(self):
        super().__init__()
        self.conversation_cache: Optional[ConversationCache] = None
        self._redis_url: Optional[str] = None

    def configure_conversation_cache(self, redis_url: Optional[str]) -> None:
        """Initialize the shared Redis cache outside the hot path."""
        if not REDIS_AVAILABLE:
            self.conversation_cache = None
            self._redis_url = None
            return

        if not redis_url:
            if self.conversation_cache:
                self._close_conversation_cache()
            self.conversation_cache = None
            self._redis_url = None
            return

        if self._redis_url == redis_url and self.conversation_cache:
            return

        if self.conversation_cache:
            self._close_conversation_cache()

        cache = ConversationCache(redis_url)
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(cache.connect())
        except Exception as exc:
            print(f"⚠️ Failed to initialize Redis cache: {exc}")
        finally:
            loop.close()

        if cache.enabled:
            self.conversation_cache = cache
            self._redis_url = redis_url
        else:
            self.conversation_cache = None
            self._redis_url = None

    def _close_conversation_cache(self) -> None:
        if not self.conversation_cache:
            return
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(self.conversation_cache.close())
        except Exception as exc:
            print(f"⚠️ Failed to close Redis cache: {exc}")
        finally:
            loop.close()
        self.conversation_cache = None
    
    def completion(self, *args, **kwargs) -> ModelResponse:
        """Sync wrapper around async implementation."""
        return asyncio.run(self.acompletion(*args, **kwargs))
    
    async def acompletion(self, *args, **kwargs) -> ModelResponse:
        """
        Async non-streaming completion with tool calling support.
        """
        try:
            # 1. Extract parameters
            model: str = kwargs.get("model", "")
            messages: List[Dict[str, Any]] = kwargs.get("messages", []) or []
            api_key: Optional[str] = kwargs.get("api_key")
            base_url: Optional[str] = kwargs.get("api_base") or "https://api.poe.com/bot/"
            
            optional: Dict[str, Any] = (kwargs.get("optional_params") or {}).copy()
            bot_name: str = _choose_bot_name(model, optional.get("bot_name"))
            
            if not api_key:
                raise CustomLLMError(401, "Missing Poe api_key")
            
            # 2. Parse tools from optional_params
            tools_raw = optional.get("tools", [])
            tools = _parse_tools_from_optional_params(tools_raw) if tools_raw else []
            
            # 3. Generate conversation ID
            conv_id = _generate_conversation_id(
                messages,
                kwargs.get("litellm_params"),
                optional,
            )
            
            # 4. Get cached messages or use current ones
            cached_messages = None
            if self.conversation_cache:
                cached_messages = await self.conversation_cache.get_messages(conv_id)
            
            if cached_messages:
                # Append only the latest user message to cached context
                if messages and messages[-1].get("role") == "user":
                    cached_messages.append(messages[-1])
                working_messages = cached_messages
            else:
                working_messages = messages
            
            # 5. Inject tool schemas into messages
            if tools:
                tool_prompt = _create_tool_injection_prompt(tools)
                working_messages = _inject_tool_prompt_into_messages(working_messages, tool_prompt)
            
            # 6. Handle thinking budget
            req_thinking = optional.get("thinking")
            budget_tokens: Optional[int] = None
            if isinstance(req_thinking, dict):
                budget_tokens = (
                    req_thinking.get("budget_tokens")
                    or req_thinking.get("budget_token")
                    or req_thinking.get("budget")
                )
            
            # 7. Convert to Poe messages
            poe_messages = _to_poe_messages(working_messages)
            _apply_thinking_budget_if_any(poe_messages, budget_tokens)
            
            # 8. Call Poe API
            temperature = kwargs.get("temperature")
            stop_sequences = kwargs.get("stop_sequences") or kwargs.get("stop")
            
            poe_kwargs = {
                "messages": poe_messages,
                "bot_name": bot_name,
                "api_key": api_key,
                "base_url": base_url,
            }
            
            if temperature is not None:
                poe_kwargs["temperature"] = temperature
            if stop_sequences is not None:
                poe_kwargs["stop_sequences"] = stop_sequences
            
            final_text = ""
            try:
                async for part in fp.get_bot_response(**poe_kwargs):
                    if getattr(part, "text", None):
                        final_text += part.text
            except Exception as e:
                raise CustomLLMError(500, f"Poe API error: {str(e)}")
            
            if not final_text:
                raise CustomLLMError(500, "Poe returned empty response")
            
            # 9. Parse tool calls from response
            remaining_text, tool_calls = _parse_tool_calls_from_text(final_text)
            
            # 10. Create content blocks (Anthropic format)
            if tool_calls:
                content_blocks = _create_anthropic_content_blocks(remaining_text, tool_calls)
            else:
                content_blocks = remaining_text
            
            # 11. Cache the conversation (with original Poe response)
            if self.conversation_cache:
                # Add assistant response to cache
                await self.conversation_cache.append_message(conv_id, {
                    "role": "assistant",
                    "content": final_text  # Store original response
                })
            
            # 12. Calculate tokens
            prompt_text = "\n".join([_extract_text(m.get("content", "")) for m in working_messages])
            prompt_tokens = _calculate_token_count(prompt_text, bot_name)
            completion_tokens = _calculate_token_count(final_text, bot_name)
            
            # 13. Build and return response
            return _build_model_response(
                model=model,
                content=content_blocks,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                finish_reason="tool_use" if tool_calls else "stop",
            )
        
        except CustomLLMError:
            raise
        except Exception as e:
            raise CustomLLMError(500, f"Unexpected error: {str(e)}")
    
    def streaming(self, *args, **kwargs) -> Iterator[GenericStreamingChunk]:
        """Sync streaming wrapper."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            async_gen = self.astreaming(*args, **kwargs)
            while True:
                try:
                    chunk = loop.run_until_complete(async_gen.__anext__())
                    yield chunk
                except StopAsyncIteration:
                    break
        finally:
            loop.close()
    
    async def astreaming(self, *args, **kwargs) -> AsyncIterator[GenericStreamingChunk]:
        """
        Async streaming completion with tool calling support.
        Note: Tool calls are only emitted once complete (can't stream partial JSON).
        """
        try:
            # Extract parameters (same as non-streaming)
            model: str = kwargs.get("model", "")
            messages: List[Dict[str, Any]] = kwargs.get("messages", []) or []
            api_key: Optional[str] = kwargs.get("api_key")
            base_url: Optional[str] = kwargs.get("api_base") or "https://api.poe.com/bot/"
            
            optional: Dict[str, Any] = (kwargs.get("optional_params") or {}).copy()
            bot_name: str = _choose_bot_name(model, optional.get("bot_name"))
            
            if not api_key:
                raise CustomLLMError(401, "Missing Poe api_key")
            
            # Parse tools and setup messages (same as non-streaming)
            tools_raw = optional.get("tools", [])
            tools = _parse_tools_from_optional_params(tools_raw) if tools_raw else []
            
            conv_id = _generate_conversation_id(
                messages,
                kwargs.get("litellm_params"),
                optional,
            )
            cached_messages = None
            if self.conversation_cache:
                cached_messages = await self.conversation_cache.get_messages(conv_id)
            
            if cached_messages:
                if messages and messages[-1].get("role") == "user":
                    cached_messages.append(messages[-1])
                working_messages = cached_messages
            else:
                working_messages = messages
            
            if tools:
                tool_prompt = _create_tool_injection_prompt(tools)
                working_messages = _inject_tool_prompt_into_messages(working_messages, tool_prompt)
            
            # Handle thinking
            req_thinking = optional.get("thinking")
            budget_tokens: Optional[int] = None
            if isinstance(req_thinking, dict):
                budget_tokens = (
                    req_thinking.get("budget_tokens")
                    or req_thinking.get("budget_token")
                    or req_thinking.get("budget")
                )
            
            poe_messages = _to_poe_messages(working_messages)
            _apply_thinking_budget_if_any(poe_messages, budget_tokens)
            
            # Stream from Poe
            temperature = kwargs.get("temperature")
            stop_sequences = kwargs.get("stop_sequences") or kwargs.get("stop")
            
            poe_kwargs = {
                "messages": poe_messages,
                "bot_name": bot_name,
                "api_key": api_key,
                "base_url": base_url,
            }
            
            if temperature is not None:
                poe_kwargs["temperature"] = temperature
            if stop_sequences is not None:
                poe_kwargs["stop_sequences"] = stop_sequences
            
            full_text = ""
            text_buffer = ""
            
            try:
                async for part in fp.get_bot_response(**poe_kwargs):
                    if getattr(part, "text", None):
                        chunk_text = part.text
                        full_text += chunk_text
                        text_buffer += chunk_text
                        
                        # Check if we might be entering a tool call (starting with {)
                        if '{' in text_buffer and '"type"' not in text_buffer:
                            # Buffer until we have complete JSON or confirm it's just text
                            continue
                        
                        # If buffer contains complete tool call, parse it
                        if '"type"' in text_buffer and '"tool_use"' in text_buffer:
                            # Try to parse tool calls
                            remaining, tool_calls = _parse_tool_calls_from_text(text_buffer)
                            
                            if tool_calls:
                                # Emit remaining text first
                                if remaining:
                                    yield {
                                        "text": remaining,
                                        "is_finished": False,
                                        "finish_reason": None,
                                        "usage": None,
                                        "index": 0,
                                        "tool_use": None,
                                    }
                                
                                # Emit tool calls
                                for tc in tool_calls:
                                    yield {
                                        "text": "",
                                        "is_finished": False,
                                        "finish_reason": None,
                                        "usage": None,
                                        "index": 0,
                                        "tool_use": {
                                            "id": tc.id,
                                            "type": "tool_use",
                                            "name": tc.name,
                                            "input": json.dumps(tc.input)
                                        },
                                    }
                                
                                text_buffer = ""
                                continue
                        
                        # Otherwise, stream text normally
                        if not ('{' in text_buffer and '"type"' not in text_buffer):
                            yield {
                                "text": text_buffer,
                                "is_finished": False,
                                "finish_reason": None,
                                "usage": None,
                                "index": 0,
                                "tool_use": None,
                            }
                            text_buffer = ""
                
                # Flush any remaining buffer
                if text_buffer:
                    remaining, tool_calls = _parse_tool_calls_from_text(text_buffer)
                    if remaining:
                        yield {
                            "text": remaining,
                            "is_finished": False,
                            "finish_reason": None,
                            "usage": None,
                            "index": 0,
                            "tool_use": None,
                        }
                    
                    for tc in tool_calls:
                        yield {
                            "text": "",
                            "is_finished": False,
                            "finish_reason": None,
                            "usage": None,
                            "index": 0,
                            "tool_use": {
                                "id": tc.id,
                                "type": "tool_use",
                                "name": tc.name,
                                "input": json.dumps(tc.input)
                            },
                        }
                
                # Cache conversation
                if self.conversation_cache:
                    await self.conversation_cache.append_message(conv_id, {
                        "role": "assistant",
                        "content": full_text
                    })
                
                # Calculate tokens and send final chunk
                prompt_text = "\n".join([_extract_text(m.get("content", "")) for m in working_messages])
                prompt_tokens = _calculate_token_count(prompt_text, bot_name)
                completion_tokens = _calculate_token_count(full_text, bot_name)
                
                yield {
                    "text": "",
                    "is_finished": True,
                    "finish_reason": "stop",
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                    "index": 0,
                    "tool_use": None,
                }
            
            except Exception as e:
                raise CustomLLMError(500, f"Poe streaming error: {str(e)}")
        
        except CustomLLMError:
            raise
        except Exception as e:
            raise CustomLLMError(500, f"Unexpected streaming error: {str(e)}")


# Create singleton instance
poe_handler = PoeLLM()


def _discover_default_redis_url() -> Optional[str]:
    """Try to discover a configured Redis URL for the Poe provider."""
    model_list = getattr(litellm, "model_list", None)
    if not isinstance(model_list, list):
        return None

    for entry in model_list:
        if not isinstance(entry, dict):
            continue
        params = entry.get("litellm_params")
        if not isinstance(params, dict):
            continue

        provider = params.get("custom_llm_provider") or params.get("provider")
        model_value = params.get("model")

        if provider == "poe" or (isinstance(model_value, str) and model_value.startswith("poe/")):
            redis_url = params.get("redis_url")
            if isinstance(redis_url, str) and redis_url.strip():
                return redis_url.strip()

    return None


def register_poe_provider(redis_url: Optional[str] = None):
    """Register the Poe provider with LiteLLM."""
    if not hasattr(litellm, 'custom_provider_map') or litellm.custom_provider_map is None:
        litellm.custom_provider_map = []
    
    already_registered = any(
        isinstance(p, dict) and p.get('provider') == 'poe' 
        for p in litellm.custom_provider_map
    )

    resolved_redis_url = (
        redis_url
        or os.getenv("POE_REDIS_URL")
        or _discover_default_redis_url()
    )
    if resolved_redis_url:
        poe_handler.configure_conversation_cache(resolved_redis_url)

    if not already_registered:
        litellm.custom_provider_map.append({
            "provider": "poe",
            "custom_handler": poe_handler,
        })
        print("✅ Poe custom provider registered (with tool calling support)!")


# Auto-register
try:
    register_poe_provider()
except Exception as e:
    print(f"⚠️ Failed to register Poe provider: {e}")
    import traceback
    traceback.print_exc()
