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
import copy
import hashlib
import time
import json
import os
import re
from typing import Any, Dict, List, Optional, AsyncIterator, Iterator, Tuple
from dataclasses import dataclass

import litellm

# Handle API shifts across litellm versions
try:
    from litellm import CustomLLM  # type: ignore[attr-defined]
except (ImportError, AttributeError):
    CustomLLM = None  # type: ignore[assignment]

if CustomLLM is None:
    try:  # Older versions expose CustomLLM under internal modules
        from litellm.llms.custom_llm import CustomLLM  # type: ignore
    except Exception:
        class CustomLLM:  # type: ignore[no-redef]
            """Fallback stub used only when litellm lacks CustomLLM (e.g., in tests)."""
            pass

try:
    from litellm import token_counter  # type: ignore[attr-defined]
except (ImportError, AttributeError):
    def token_counter(*, model: str, text: str) -> int:
        return max(1, len(text) // 4)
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


def _generate_conversation_id(messages: List[Dict[str, Any]]) -> Tuple[str, bool]:
    """
    Resolve the conversation identifier.

    Generates a deterministic identifier from the first user message once
    system reminders have been normalized out of the way.
    """
    for msg in messages:
        if msg.get("role") == "user":
            serialized = json.dumps(msg, sort_keys=True, default=str)
            digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
            return digest[:16], True

    serialized_all = json.dumps(messages, sort_keys=True, default=str)
    digest = hashlib.sha256(serialized_all.encode("utf-8")).hexdigest()
    return digest[:16], True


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
    
    tools_compact = json.dumps(tools_json, separators=(",", ":"), ensure_ascii=True)

    prompt = f"""# Available Tools

You have access to the following tools that can perform actions:

{tools_compact}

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
        (remaining_text, tool_calls) where remaining_text has tool JSON removed.
    """
    tool_calls: List[ToolCall] = []
    remaining_parts: List[str] = []
    cursor = 0
    text_length = len(text)

    while cursor < text_length:
        start = text.find('{"type"', cursor)
        if start == -1:
            break

        brace_depth = 0
        in_string = False
        escape = False
        end = start

        while end < text_length:
            char = text[end]

            if in_string:
                if escape:
                    escape = False
                elif char == '\\':
                    escape = True
                elif char == '"':
                    in_string = False
            else:
                if char == '"':
                    in_string = True
                elif char == '{':
                    brace_depth += 1
                elif char == '}':
                    brace_depth -= 1
                    if brace_depth == 0:
                        end += 1
                        break
            end += 1

        if brace_depth != 0:
            # Unbalanced JSON, append rest and stop parsing
            remaining_parts.append(text[cursor:])
            cursor = text_length
            break

        candidate = text[start:end]
        try:
            tool_data = json.loads(candidate)
        except json.JSONDecodeError:
            # Not valid JSON, keep searching from the next character
            remaining_parts.append(text[cursor:start + 1])
            cursor = start + 1
            continue

        if tool_data.get("type") != "tool_use":
            remaining_parts.append(text[cursor:end])
            cursor = end
            continue

        tool_calls.append(
            ToolCall(
                id=tool_data.get("id", f"call_{int(time.time())}"),
                name=tool_data.get("name", ""),
                input=tool_data.get("input", {}) if isinstance(tool_data.get("input"), dict) else {},
            )
        )

        # Append preceding text, trimming trailing newlines so we don't leave empty gaps
        preceding = text[cursor:start]
        if preceding.endswith("\n"):
            preceding = preceding.rstrip("\n")
        remaining_parts.append(preceding)
        cursor = end

    if cursor < text_length:
        remaining_parts.append(text[cursor:])

    remaining_text = "".join(remaining_parts)
    remaining_text = re.sub(r"\n{3,}", "\n\n", remaining_text).strip()
    return remaining_text, tool_calls


def _find_json_end(payload: str, start_index: int) -> Optional[int]:
    """Return index after the matching closing brace for a JSON object starting at start_index."""
    depth = 0
    in_string = False
    escape = False

    for idx in range(start_index, len(payload)):
        char = payload[idx]

        if in_string:
            if escape:
                escape = False
            elif char == '\\':
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return idx + 1

    return None


def _consume_stream_buffer(buffer: str) -> Tuple[List[str], List[ToolCall], str]:
    """
    Consume as much of the buffer as possible, emitting plain-text segments and complete tool calls.

    Returns:
        (plain_chunks, tool_calls, remaining_buffer)
    """
    plain_chunks: List[str] = []
    tool_calls: List[ToolCall] = []
    working = buffer

    while working:
        brace_index = working.find('{')
        if brace_index == -1:
            if working:
                plain_chunks.append(working)
            working = ""
            break

        if brace_index > 0:
            prefix = working[:brace_index]
            if prefix:
                plain_chunks.append(prefix)
            working = working[brace_index:]

        json_end = _find_json_end(working, 0)
        if json_end is None:
            return plain_chunks, tool_calls, working

        candidate = working[:json_end]
        try:
            tool_data = json.loads(candidate)
        except json.JSONDecodeError:
            plain_chunks.append(candidate)
            working = working[json_end:]
            continue

        if tool_data.get("type") == "tool_use":
            tool_calls.append(
                ToolCall(
                    id=tool_data.get("id", f"call_{int(time.time())}"),
                    name=tool_data.get("name", ""),
                    input=tool_data.get("input", {}) if isinstance(tool_data.get("input"), dict) else {},
                )
            )
        else:
            plain_chunks.append(candidate)

        working = working[json_end:]

    return plain_chunks, tool_calls, working


def _safe_serialize_for_debug(data: Any) -> str:
    """Serialize data for debug logging without risking runtime errors."""
    try:
        return json.dumps(data, indent=2, ensure_ascii=True, default=str)
    except TypeError:
        return str(data)


def _debug_log_conversation_state(
    context: str,
    conversation_id: str,
    original_messages: List[Dict[str, Any]],
    working_messages: List[Dict[str, Any]],
) -> None:
    """Print conversation state for debugging."""
    print(f"[poe_provider][{context}] conversation_id={conversation_id}")
    print(f"[poe_provider][{context}] original_messages={_safe_serialize_for_debug(original_messages)}")
    print(f"[poe_provider][{context}] working_messages={_safe_serialize_for_debug(working_messages)}")


def _merge_conversations(
    cached: Optional[List[Dict[str, Any]]],
    incoming: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Merge cached conversation history with the latest client-provided messages.

    Similar to OpenAI provider's approach:
    1. Normalizes messages by removing ephemeral fields
    2. Finds the longest common prefix
    3. Appends only new messages from incoming

    This handles cases where Claude Code CLI sends messages in separate requests
    with varying system message content or tool injection prompts.
    """
    if not cached:
        return copy.deepcopy(incoming)

    def _canonicalize(msg: Dict[str, Any]) -> str:
        """
        Normalize a message for comparison, similar to OpenAI's transform_request.
        Removes ephemeral fields like metadata, cache_control, and tool injection prompts.
        """
        simplified = copy.deepcopy(msg)
        # Remove fields that don't affect message identity
        simplified.pop("metadata", None)
        simplified.pop("cache_control", None)

        content = simplified.get("content")
        if isinstance(content, list):
            filtered_blocks = []
            for block in content:
                if isinstance(block, dict):
                    # Remove cache_control from content blocks
                    block = {k: v for k, v in block.items() if k not in ("cache_control",)}

                    # Skip tool injection prompts (they're regenerated each request)
                    text_value = block.get("text")
                    if isinstance(text_value, str):
                        # Skip tool schema injection
                        if text_value.startswith("# Available Tools"):
                            continue
                        # Skip system reminders (they're moved to system message)
                        if text_value.startswith("<system-reminder>"):
                            continue

                    filtered_blocks.append(block)
            simplified["content"] = filtered_blocks
        elif isinstance(content, str):
            # Skip tool injection and system reminders in string content
            if content.startswith("# Available Tools") or content.startswith("<system-reminder>"):
                simplified["content"] = ""

        return json.dumps(simplified, sort_keys=True, default=str)

    cached_copy = copy.deepcopy(cached)
    incoming_copy = copy.deepcopy(incoming)

    # Canonicalize all messages for comparison
    cached_serialized = [_canonicalize(msg) for msg in cached_copy]
    incoming_serialized = [_canonicalize(msg) for msg in incoming_copy]

    # Find longest common prefix (similar to OpenAI's message validation)
    index = 0
    max_common = min(len(cached_serialized), len(incoming_serialized))
    while index < max_common and cached_serialized[index] == incoming_serialized[index]:
        index += 1

    # If incoming is a subset of cached, return cached as-is
    if index >= len(incoming_copy):
        return cached_copy

    # Merge: cached messages + new messages from incoming
    merged = cached_copy[:index] if index > 0 else []
    merged.extend(incoming_copy[index:])
    return merged


def _normalize_system_reminders(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Move hidden system reminders from user messages into the system message to
    preserve instruction hierarchy.

    Similar to OpenAI's message transformation approach - normalizes message structure
    before processing to ensure consistent handling.
    """
    normalized = copy.deepcopy(messages)

    # Find or create system message
    system_index: Optional[int] = None
    for idx, msg in enumerate(normalized):
        if msg.get("role") == "system":
            system_index = idx
            break

    inserted_system = False
    if system_index is None:
        normalized.insert(0, {"role": "system", "content": []})
        system_index = 0
        inserted_system = True

    system_message = normalized[system_index]
    sys_content = system_message.get("content")

    # Normalize system message content to list format
    if isinstance(sys_content, list):
        sys_blocks = sys_content
    elif isinstance(sys_content, str):
        sys_blocks = [{"type": "text", "text": sys_content}]
    elif sys_content is None:
        sys_blocks = []
    else:
        sys_blocks = [{"type": "text", "text": str(sys_content)}]
    system_message["content"] = sys_blocks

    reminder_prefix = "<system-reminder>"
    moved_any = False

    # Move system reminders from user messages to system message
    for msg in normalized:
        if msg is system_message:
            continue
        if msg.get("role") != "user":
            continue

        content = msg.get("content")
        if isinstance(content, list):
            kept_blocks = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_value = block.get("text", "")
                    if isinstance(text_value, str) and text_value.startswith(reminder_prefix):
                        # Move to system message, removing cache_control if present
                        reminder_block = {k: v for k, v in block.items() if k != "cache_control"}
                        sys_blocks.append(reminder_block)
                        moved_any = True
                        continue
                kept_blocks.append(block)
            msg["content"] = kept_blocks
        elif isinstance(content, str):
            if content.startswith(reminder_prefix):
                sys_blocks.append({"type": "text", "text": content})
                msg["content"] = ""
                moved_any = True

    # Clean up empty system message if we inserted it but found no reminders
    if moved_any:
        if not sys_blocks:
            system_message["content"] = ""
    elif inserted_system:
        normalized.pop(system_index)

    return normalized


def _tool_call_to_openai_message(tool_call: ToolCall) -> Dict[str, Any]:
    """Convert internal ToolCall to OpenAI ChatCompletion tool_call object."""
    tool_name = tool_call.name or "unnamed_tool"
    return {
        "id": tool_call.id,
        "type": "function",
        "function": {
            "name": tool_name,
            "arguments": json.dumps(tool_call.input or {}),
        },
    }


def _tool_call_to_openai_chunk(tool_call: ToolCall, index: int = 0) -> Dict[str, Any]:
    """Convert internal ToolCall to OpenAI-compatible streaming tool chunk."""
    chunk = _tool_call_to_openai_message(tool_call)
    chunk["index"] = index
    return chunk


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


def _convert_tool_use_blocks_from_content(content: Any) -> List[str]:
    """Collect tool_use blocks embedded within message content."""
    serialized_blocks: List[str] = []
    if not isinstance(content, list):
        return serialized_blocks

    for block in content:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            try:
                serialized_blocks.append(json.dumps(block, ensure_ascii=True, default=str))
            except (TypeError, ValueError):
                serialized_blocks.append(str(block))
    return serialized_blocks


def _convert_tool_calls_to_text(tool_calls: Any) -> List[str]:
    """Convert OpenAI-style tool_calls into textual JSON blocks Poe can ingest."""
    rendered_calls: List[str] = []
    if not isinstance(tool_calls, list):
        return rendered_calls

    for call in tool_calls:
        if not isinstance(call, dict):
            continue

        call_type = call.get("type")
        if call_type == "function":
            function_payload = call.get("function") or {}
            if not isinstance(function_payload, dict):
                function_payload = {}

            name = function_payload.get("name") or ""
            arguments = function_payload.get("arguments")
            parsed_args: Any = {}
            if isinstance(arguments, str):
                try:
                    parsed_args = json.loads(arguments)
                except json.JSONDecodeError:
                    parsed_args = arguments
            elif arguments is not None:
                parsed_args = arguments

            tool_use_payload: Dict[str, Any] = {
                "type": "tool_use",
                "id": call.get("id") or f"call_{int(time.time() * 1000)}",
                "name": name,
                "input": parsed_args if parsed_args is not None else {},
            }
            try:
                rendered_calls.append(json.dumps(tool_use_payload, ensure_ascii=True, default=str))
            except (TypeError, ValueError):
                rendered_calls.append(str(tool_use_payload))
        elif call_type == "tool_use":
            try:
                rendered_calls.append(json.dumps(call, ensure_ascii=True, default=str))
            except (TypeError, ValueError):
                rendered_calls.append(str(call))
        else:
            try:
                rendered_calls.append(json.dumps(call, ensure_ascii=True, default=str))
            except (TypeError, ValueError):
                rendered_calls.append(str(call))

    return rendered_calls


def _to_poe_messages(messages: List[Dict[str, Any]]) -> List[fp.ProtocolMessage]:
    """
    Convert OpenAI/Anthropic-style chat messages to Poe ProtocolMessage objects.
    Handles tool_result blocks from Claude Code CLI.
    """
    poe_msgs: List[fp.ProtocolMessage] = []
    
    for m in messages:
        raw_role = m.get("role", "user")
        poe_role = "user"
        if raw_role == "assistant":
            poe_role = "bot"
        elif raw_role == "system":
            poe_role = "system"
        elif raw_role == "tool":
            poe_role = "user"

        if raw_role == "tool":
            base_text = _extract_text(m.get("content", ""))
            tool_call_id = m.get("tool_call_id")
            if tool_call_id:
                combined = f"[Tool Result for {tool_call_id}]\n{base_text}"
            else:
                combined = base_text
            content_parts = [combined]
        else:
            content_parts = []
            base_text = _extract_text(m.get("content", ""))
            if base_text:
                content_parts.append(base_text)
            content_parts.extend(_convert_tool_use_blocks_from_content(m.get("content", "")))
            if raw_role == "assistant":
                content_parts.extend(_convert_tool_calls_to_text(m.get("tool_calls")))

        combined_content = "\n\n".join(part for part in content_parts if part)
        poe_msgs.append(
            fp.ProtocolMessage(
                role=poe_role,
                content=combined_content,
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
    tool_prompt: str,
) -> List[Dict[str, Any]]:
    """
    Inject tool schemas into the conversation.
    Adds a system message or appends to existing system message.

    Similar to OpenAI's transform_request which modifies messages in-place,
    but we create a deep copy to avoid side effects.
    """
    if not tool_prompt:
        return copy.deepcopy(messages)

    modified_messages = copy.deepcopy(messages)

    def _ensure_text_blocks(msg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Normalize message content to list of blocks."""
        content = msg.get("content")
        if isinstance(content, list):
            return content
        if isinstance(content, str):
            blocks = [{"type": "text", "text": content}]
        elif content is None:
            blocks = []
        else:
            blocks = [{"type": "text", "text": str(content)}]
        msg["content"] = blocks
        return blocks

    cache_control = {"type": "ephemeral", "ttl": 3600}

    # Append to existing system message or create new one
    if modified_messages and modified_messages[0].get("role") == "system":
        system_message = modified_messages[0]
        blocks = _ensure_text_blocks(system_message)
        blocks.append({"type": "text", "text": tool_prompt})
        existing_cache_control = system_message.get("cache_control")
        if isinstance(existing_cache_control, dict):
            existing_cache_control.setdefault("type", "ephemeral")
            existing_cache_control["ttl"] = 3600
        else:
            system_message["cache_control"] = cache_control
        return modified_messages

    # Create new system message at the beginning
    modified_messages.insert(0, {
        "role": "system",
        "content": [{"type": "text", "text": tool_prompt}],
        "cache_control": cache_control,
    })
    return modified_messages


def _transform_messages(
    messages: List[Dict[str, Any]],
    tools: List[ToolSchema],
    cached_messages: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Transform and merge messages similar to OpenAI's request transformation.

    This is the main entry point for message processing, analogous to:
    - OpenAI's transform_request() -> _transform_messages() flow

    Steps:
    1. Normalize system reminders
    2. Merge with cached conversation history
    3. Normalize again (in case cached had different structure)
    4. Inject tool schemas if present

    Args:
        messages: Incoming messages from client
        tools: Parsed tool schemas
        cached_messages: Previously cached conversation (if any)

    Returns:
        Fully transformed message list ready for Poe API
    """
    # Step 1: Normalize incoming messages
    normalized_incoming = _normalize_system_reminders(messages)

    # Step 2: Merge with cached history
    merged = _merge_conversations(cached_messages, normalized_incoming)

    # Step 3: Normalize merged result (ensures consistency)
    merged = _normalize_system_reminders(merged)

    # Step 4: Inject tool schemas if any
    if tools:
        tool_prompt = _create_tool_injection_prompt(tools)
        merged = _inject_tool_prompt_into_messages(merged, tool_prompt)

    return merged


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
    text: str,
    tool_calls: List[ToolCall],
    prompt_tokens: int,
    completion_tokens: int,
    finish_reason: str = "stop",
    provider_specific_fields: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> ModelResponse:
    """Construct an OpenAI-compatible ModelResponse with optional tool calls."""
    openai_tool_calls = [_tool_call_to_openai_message(tc) for tc in tool_calls]

    message_kwargs: Dict[str, Any] = {
        "role": "assistant",
        "provider_specific_fields": provider_specific_fields or None,
    }
    if metadata:
        message_kwargs["metadata"] = metadata
    if text:
        message_kwargs["content"] = text
    else:
        message_kwargs["content"] = ""

    if openai_tool_calls:
        message_kwargs["tool_calls"] = openai_tool_calls

    resolved_finish = finish_reason
    if openai_tool_calls and finish_reason in ("stop", "tool_use", "", None):
        resolved_finish = "tool_calls"

    return ModelResponse(
        id=f"poe-{int(time.time())}",
        choices=[
            Choices(
                finish_reason=resolved_finish,
                index=0,
                message=Message(**message_kwargs),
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

        Message processing flow (similar to OpenAI provider):
        1. Extract parameters and validate
        2. Parse tools from optional_params
        3. Generate conversation ID
        4. Retrieve cached messages
        5. Transform messages (normalize + merge + inject tools)
        6. Convert to Poe format and call API
        7. Parse response and extract tool calls
        8. Cache updated conversation
        9. Return ModelResponse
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

            # 3. Generate conversation ID from normalized messages
            # Note: We normalize before ID generation to ensure consistency
            normalized_for_id = _normalize_system_reminders(messages)
            conv_id, _ = _generate_conversation_id(normalized_for_id)

            # 4. Retrieve cached messages
            cached_messages: Optional[List[Dict[str, Any]]] = None
            if self.conversation_cache:
                cached_messages = await self.conversation_cache.get_messages(conv_id)

            # 5. Transform messages using centralized function (like OpenAI's transform_request)
            working_messages = _transform_messages(
                messages=messages,
                tools=tools,
                cached_messages=cached_messages,
            )

            _debug_log_conversation_state(
                "completion",
                conv_id,
                messages,
                working_messages,
            )
            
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
            
            # 10. Create Anthropic-style content for downstream consumers (optional)
            provider_fields: Optional[Dict[str, Any]] = None
            if tool_calls:
                provider_fields = {
                    "anthropic_content": _create_anthropic_content_blocks(
                        remaining_text, tool_calls
                    )
                }

            # 11. Cache the conversation (with original Poe response)
            if self.conversation_cache:
                conversation_snapshot = copy.deepcopy(working_messages)
                assistant_entry: Dict[str, Any] = {
                    "role": "assistant",
                    "content": final_text,
                }
                if tool_calls:
                    assistant_entry["tool_calls"] = [
                        _tool_call_to_openai_message(tc) for tc in tool_calls
                    ]
                conversation_snapshot.append(assistant_entry)
                await self.conversation_cache.set_messages(conv_id, conversation_snapshot)

            # 12. Calculate tokens
            prompt_text = "\n".join([_extract_text(m.get("content", "")) for m in working_messages])
            prompt_tokens = _calculate_token_count(prompt_text, bot_name)
            completion_tokens = _calculate_token_count(final_text, bot_name)
            
            # 13. Build and return response
            return _build_model_response(
                model=model,
                text=remaining_text,
                tool_calls=tool_calls,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                finish_reason="tool_use" if tool_calls else "stop",
                provider_specific_fields=provider_fields,
                metadata=None,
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

        Uses the same message transformation flow as acompletion for consistency.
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

            # Generate conversation ID from normalized messages
            normalized_for_id = _normalize_system_reminders(messages)
            conv_id, _ = _generate_conversation_id(normalized_for_id)

            # Retrieve cached messages
            cached_messages: Optional[List[Dict[str, Any]]] = None
            if self.conversation_cache:
                cached_messages = await self.conversation_cache.get_messages(conv_id)

            # Transform messages using centralized function (like OpenAI's transform_request)
            working_messages = _transform_messages(
                messages=messages,
                tools=tools,
                cached_messages=cached_messages,
            )

            _debug_log_conversation_state(
                "streaming",
                conv_id,
                messages,
                working_messages,
            )
            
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
            emitted_tool_use = False
            
            try:
                async for part in fp.get_bot_response(**poe_kwargs):
                    if getattr(part, "text", None):
                        chunk_text = part.text
                        full_text += chunk_text
                        text_buffer += chunk_text

                        plain_chunks, tool_calls, text_buffer_after = _consume_stream_buffer(text_buffer)

                        print(f"[stream] chunk_text={chunk_text!r}")
                        print(f"[stream] full_text={full_text!r}")
                        print(f"[stream] text_buffer(before)={text_buffer!r}")
                        print(f"[stream] plain_chunks(from_chunk)={plain_chunks!r}")
                        print(f"[stream] tool_calls(from_chunk)={tool_calls!r}")
                        print(f"[stream] text_buffer(after)={text_buffer_after!r}")
                        text_buffer = text_buffer_after

                        for plain in plain_chunks:
                            if plain:
                                yield {
                                    "text": plain,
                                    "is_finished": False,
                                    "finish_reason": None,
                                    "usage": None,
                                    "index": 0,
                                    "tool_use": None,
                                }

                        for idx, tc in enumerate(tool_calls):
                            openai_chunk = _tool_call_to_openai_chunk(tc, index=idx)
                            yield {
                                "text": "",
                                "is_finished": False,
                                "finish_reason": None,
                                "usage": None,
                                "index": 0,
                                "tool_use": openai_chunk,
                            }
                            emitted_tool_use = True
                
                # Flush any remaining buffer
                if text_buffer:
                    print(f"[flush] text_buffer(before)={text_buffer!r}")
                    plain_chunks, tool_calls, remaining_buffer = _consume_stream_buffer(text_buffer)
                    print(f"[flush] plain_chunks={plain_chunks!r}")
                    print(f"[flush] tool_calls={tool_calls!r}")
                    print(f"[flush] remaining_buffer(after)={remaining_buffer!r}")

                    for plain in plain_chunks:
                        if plain:
                            yield {
                                "text": plain,
                                "is_finished": False,
                                "finish_reason": None,
                                "usage": None,
                                "index": 0,
                                "tool_use": None,
                            }

                    for idx, tc in enumerate(tool_calls):
                        openai_chunk = _tool_call_to_openai_chunk(tc, index=idx)
                        yield {
                            "text": "",
                            "is_finished": False,
                            "finish_reason": None,
                            "usage": None,
                            "index": 0,
                            "tool_use": openai_chunk,
                        }
                        emitted_tool_use = True
                    if remaining_buffer:
                        yield {
                            "text": remaining_buffer,
                            "is_finished": False,
                            "finish_reason": None,
                            "usage": None,
                            "index": 0,
                            "tool_use": None,
                        }
                    text_buffer = ""
                
                # Cache conversation
                if self.conversation_cache:
                    conversation_snapshot = copy.deepcopy(working_messages)
                    _, cached_tool_calls = _parse_tool_calls_from_text(full_text)
                    assistant_entry: Dict[str, Any] = {
                        "role": "assistant",
                        "content": full_text,
                    }
                    if cached_tool_calls:
                        assistant_entry["tool_calls"] = [
                            _tool_call_to_openai_message(tc) for tc in cached_tool_calls
                        ]
                    conversation_snapshot.append(assistant_entry)
                    await self.conversation_cache.set_messages(conv_id, conversation_snapshot)
                
                # Calculate tokens and send final chunk
                prompt_text = "\n".join([_extract_text(m.get("content", "")) for m in working_messages])
                prompt_tokens = _calculate_token_count(prompt_text, bot_name)
                completion_tokens = _calculate_token_count(full_text, bot_name)
                
                yield {
                    "text": "",
                    "is_finished": True,
                    "finish_reason": "tool_use" if emitted_tool_use else "stop",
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
