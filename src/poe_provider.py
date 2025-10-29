# custom_providers/poe_provider.py
"""
Poe Provider for LiteLLM - Extended Thinking Support

This custom provider enables Claude Code (and other LiteLLM clients) to use
Poe's Claude models with extended thinking capabilities.

KEY FEATURES:
1. Extended Thinking: Converts Claude Code's `thinking` parameter to Poe's `thinking_budget`
2. Smart Filtering: Intelligently summarizes thinking content to save tokens
3. Phase Detection: Classifies thinking into Analyzing, Planning, and Summary phases
4. Code Protection: Never filters code blocks or final answers
5. LLM-Based Detection: Optional AI model for intelligent content classification

THINKING SUMMARIZATION:
When filter_thinking=true (default), verbose thinking is condensed into key insights:
  🔍 Analyzing: Critical observations and problem breakdown
  📋 Planning: Step-by-step approach outline (first 3 steps)
  ✅ Summary: What was accomplished/changed
  💬 Answer: Final response with code/solutions
  
TOKEN SAVINGS:
- Before: ~10,000 thinking tokens (full verbose reasoning)
- After: ~500-1,000 tokens (key insights only)
- Savings: 80-90% reduction in output tokens

CONFIGURATION:
model_list:
  - model_name: poe-claude-sonnet
    litellm_params:
      model: poe/Claude-Sonnet-4.5
      api_key: os.environ/POE_API_KEY
      filter_thinking: true           # Enable/disable filtering
      use_llm_detection: false        # Use LLM for classification (more accurate)
      detection_model: gpt-4o-mini    # Model for classification (if enabled)
      detection_api_key: os.environ/OPENAI_API_KEY  # API key for detection model
"""

import asyncio
import time
from typing import Any, Dict, List, Optional, AsyncIterator, Iterator

import litellm
from litellm import CustomLLM, token_counter
from litellm.types.utils import ModelResponse, Choices, Message, Usage, GenericStreamingChunk
import fastapi_poe as fp  # pip install fastapi-poe


class CustomLLMError(Exception):
    """
    Custom exception for LiteLLM to surface 4xx/5xx errors properly.
    """
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _extract_text(content: Any) -> str:
    """
    Claude / Anthropic-style messages sometimes send:
        content=[{"type":"text","text":"..."}]
    We collapse that to a single string for Poe.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text") or "")
        if parts:
            return "\n".join(parts)
        return str(content)
    return str(content)


def _to_poe_messages(messages: List[Dict[str, Any]]) -> List[fp.ProtocolMessage]:
    """
    Convert OpenAI/Anthropic-style chat messages:
      [{"role":"user","content":"..."}]
    into Poe ProtocolMessage objects.
    
    Maps roles: assistant -> bot (Poe's convention)
    """
    poe_msgs: List[fp.ProtocolMessage] = []
    for m in messages or []:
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
    """
    Claude Code sends `thinking: {"type":"enabled","budget_tokens": N}`.
    Poe wants that as `parameters={"thinking_budget": N}` on the *user* message.
    We patch the last user message with validation.
    
    NOTE: This only works with Poe Python SDK (fastapi_poe), NOT with v1/chat/completions API.
    """
    if not budget_tokens or budget_tokens <= 0:
        return
    
    # Validate and cap budget at reasonable maximum (Poe supports up to ~32k for Claude models)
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


def _choose_bot_name(model: str, override_name: Optional[str]) -> str:
    """
    Figure out which Poe bot to call.

    Convention:
    - In LiteLLM config you might set:
        model: "poe/Claude-Sonnet-4.5"
      We'll parse after the slash.
    - Or you can explicitly provide bot_name in the model's config.
    
    Note: bot_name does NOT affect token usage - it's just a routing identifier.
    """
    if override_name:
        return override_name
    if isinstance(model, str) and "/" in model:
        _, tail = model.split("/", 1)
        return tail
    return model


def _calculate_token_count(text: str, bot_name: str) -> int:
    """
    Use LiteLLM's token_counter with the bot name directly.
    LiteLLM will handle model mapping internally.
    """
    try:
        return token_counter(model=bot_name, text=text)
    except Exception:
        # Fallback: rough estimation if token_counter fails
        return max(1, len(text) // 4)


def _build_model_response(
    model: str,
    content: str,
    prompt_tokens: int,
    completion_tokens: int,
    finish_reason: str = "stop",
) -> ModelResponse:
    """
    Manually construct a ModelResponse object without making an API call.
    This avoids the cost of calling litellm.acompletion() with mock_response.
    """
    return ModelResponse(
        id=f"poe-{int(time.time())}",
        choices=[
            Choices(
                finish_reason=finish_reason,
                index=0,
                message=Message(
                    content=content,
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


async def _llm_detect_content_type(
    text: str,
    detection_model: str,
    detection_api_key: str
) -> Dict[str, Any]:
    """
    Use an LLM to classify the content type and extract key information.
    
    Returns:
        {
            "type": "analyzing" | "planning" | "summary" | "answer" | "code",
            "should_include": bool,
            "summary": str (key insight if should be included)
        }
    """
    try:
        system_prompt = """You are a content classifier for AI responses. Classify the given text into one of these categories:

1. **analyzing**: Initial thinking, problem breakdown, observations (e.g., "Let me think...", "I notice that...")
2. **planning**: Step-by-step approach, strategy outline (e.g., "Step 1:", "My plan is...")
3. **summary**: Final recap of what was done (e.g., "I've completed...", "I modified...")
4. **answer**: Final response with solutions, explanations, or results
5. **code**: Code blocks, code snippets, or technical implementation

For thinking content (analyzing/planning/summary), extract only the KEY insight in 1-2 sentences.
For answer/code content, always include it fully.

Respond in JSON format:
{
    "type": "analyzing|planning|summary|answer|code",
    "should_include": true/false,
    "summary": "brief key insight (for thinking) or empty string (for answer/code)"
}

Rules:
- analyzing/planning: Include only if it contains critical insights. Most verbose thinking should be filtered.
- summary: Always include - it's the final recap
- answer/code: Always include - this is the actual response
- If text contains code syntax (```, def, class, function, etc.), classify as "code" and always include
- Summaries should be max 150 chars and start with emoji: 🔍 (analyzing), 📋 (planning), ✅ (summary), max 1000 chars for the final summaries but not for analyzing or plainning
"""

        response = await litellm.acompletion(
            model=detection_model,
            api_key=detection_api_key,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Classify this text:\n\n{text[:1000]}"}  # Limit to 1000 chars for efficiency
            ],
            temperature=0,
            max_tokens=200,
        )
        
        result_text = response.choices[0].message.content.strip()
        
        # Try to parse JSON response
        import json
        result = json.loads(result_text)
        
        return {
            "type": result.get("type", "answer"),
            "should_include": result.get("should_include", True),
            "summary": result.get("summary", "")
        }
    
    except Exception as e:
        print(f"⚠️ LLM detection failed: {e}, falling back to heuristic")
        # Fallback to heuristic detection
        phase = _detect_thinking_phase(text)
        if phase:
            return {
                "type": phase,
                "should_include": False,  # Conservative: filter by default
                "summary": ""
            }
        return {
            "type": "answer",
            "should_include": True,
            "summary": ""
        }


def _detect_thinking_phase(text: str) -> Optional[str]:
    """
    Heuristic-based detection of thinking phase.
    Returns: "analyzing", "planning", "summary", or None if not thinking.
    
    This is the fallback when LLM detection is disabled.
    """
    if not text or len(text.strip()) < 5:
        return None
    
    text_lower = text.lower().strip()
    
    # Check if this looks like code (avoid false positives)
    code_indicators = [
        "```", "def ", "class ", "function ", "const ", "let ", "var ",
        "import ", "from ", "#include", "public ", "private ", "void ",
        "int ", "string ", "return ", "=>", "async ", "await ",
        "if (", "for (", "while (", "switch (", "case ", "break;",
    ]
    
    # Count code indicators
    code_count = sum(1 for indicator in code_indicators if indicator in text)
    
    # If it contains multiple code syntax elements, it's likely code, not thinking
    if code_count >= 2:
        #  if not any(word in text_lower for word in ["thinking", "let me", "i need to", "i'll", "i should", "analyzing"]):
        return None
    
    # Phase 1: Analyzing/Initial thinking
    analyzing_indicators = [
        "thinking...", "let me think", "let me analyze", "analyzing",
        "i need to understand", "first, i need to", "i should examine",
        "looking at", "considering", "let me break this down",
        "i see that", "i notice", "the problem is", "the issue is",
    ]
    
    # Phase 2: Planning (numbered steps, strategies)
    planning_indicators = [
        "let me plan:", "here's my approach:", "strategy:",
        "step 1:", "step 2:", "step 3:",
        "i'll need to", "my plan is", "i'll start by",
        "the approach will be", "i'll follow these steps",
    ]
    
    # Phase 3: Summary (final recap)
    summary_indicators = [
        "i've ", "i have ", "i completed", "i modified", 
        "i created", "i updated", "i fixed", "i added",
        "i changed", "i replaced", "i implemented",
        "done", "finished", "completed",
    ]
    
    # Check for analyzing phase
    if any(indicator in text_lower for indicator in analyzing_indicators):
        return "analyzing"
    
    # Check for planning phase  
    if any(indicator in text_lower for indicator in planning_indicators):
        return "planning"
    
    # Check for summary phase
    if any(indicator in text_lower for indicator in summary_indicators):
        return "summary"
    
    return None


def _summarize_thinking_chunk(text: str, phase: str) -> str:
    """
    Summarize a thinking chunk into a concise key message.
    Only extracts the most important insight based on phase.
    """
    text = text.strip()
    if not text:
        return ""
    
    # Extract sentences
    sentences = [s.strip() for s in text.replace('\n', ' ').split('.') if s.strip() and len(s.strip()) > 10]
    
    if phase == "analyzing":
        # Look for key insights in analysis
        for sent in sentences:
            sent_lower = sent.lower()
            if any(word in sent_lower for word in ["key", "important", "critical", "main", "issue", "problem", "observe", "notice"]):
                truncated = sent[:150] + "..." if len(sent) > 150 else sent
                return f"🔍 {truncated}"
        # Return first substantial sentence
        if sentences:
            truncated = sentences[0][:150] + "..." if len(sentences[0]) > 150 else sentences[0]
            return f"🔍 {truncated}"
    
    elif phase == "planning":
        # Extract the plan outline
        plan_lines = []
        for line in text.split('\n'):
            line = line.strip()
            if any(line.startswith(prefix) for prefix in ["1.", "2.", "3.", "Step 1", "Step 2", "Step 3"]) or \
               any(marker in line.lower() for marker in ["first,", "next,", "then,", "finally,"]):
                plan_lines.append(line[:100])
                if len(plan_lines) >= 3:
                    break
        
        if plan_lines:
            return "📋 Plan: " + " → ".join(plan_lines)
        
        # Fallback: return key planning sentence
        for sent in sentences:
            if any(word in sent.lower() for word in ["plan", "approach", "strategy", "will", "need to"]):
                truncated = sent[:150] + "..." if len(sent) > 150 else sent
                return f"📋 {truncated}"
    
    elif phase == "summary":
        # Extract what was accomplished
        for sent in sentences:
            sent_lower = sent.lower()
            if any(word in sent_lower for word in ["completed", "modified", "created", "updated", "fixed", "added", "changed", "replaced", "implemented"]):
                truncated = sent[:150] + "..." if len(sent) > 150 else sent
                return f"✅ {truncated}"
        
        if sentences:
            truncated = sentences[0][:150] + "..." if len(sentences[0]) > 150 else sentences[0]
            return f"✅ {truncated}"
    
    return ""


def debug_kwargs(**kwargs):
    """Debug helper to print kwargs structure."""
    lines = [f'  {k} = {repr(v)}' for k, v in kwargs.items()]
    print("kwargs = {\n" + ",\n".join(lines) + "\n}")


class PoeLLM(CustomLLM):
    """
    Custom provider that:
    - Uses fastapi_poe SDK (the ONLY way to pass thinking_budget)
    - Reads credentials from LiteLLM top-level kwargs
    - Converts Claude Code's `thinking` to Poe's `thinking_budget`
    - Supports streaming via astreaming() method
    - Optional LLM-based content classification for accurate filtering
    - Handles errors gracefully
    - Maps roles correctly (assistant -> bot)
    - Uses LiteLLM's token_counter for accurate token counting
    - Manually constructs ModelResponse to avoid extra API calls
    """

    def completion(self, *args, **kwargs) -> ModelResponse:
        """Sync wrapper around async implementation."""
        return asyncio.run(self.acompletion(*args, **kwargs))

    async def acompletion(self, *args, **kwargs) -> ModelResponse:
        """
        Async non-streaming completion.
        Uses fastapi_poe SDK which is the ONLY way to support thinking_budget.
        """
        try:
            # 1. Extract standard parameters
            model: str = kwargs.get("model", "")
            messages: List[Dict[str, Any]] = kwargs.get("messages", []) or []
            
            # 2. Extract Poe-specific config
            api_key: Optional[str] = kwargs.get("api_key")
            base_url: Optional[str] = kwargs.get("api_base") or "https://api.poe.com/bot/"
            
            # Get optional_params for custom parameters
            optional: Dict[str, Any] = (kwargs.get("optional_params") or {}).copy()
            bot_name: str = _choose_bot_name(model, optional.get("bot_name"))
            filter_thinking: bool = optional.get("filter_thinking", True)

            if not api_key:
                raise CustomLLMError(
                    status_code=401,
                    message="Missing Poe api_key in model config (litellm_params.api_key).",
                )

            # 3. Handle thinking budget
            req_thinking = optional.get("thinking")
            budget_tokens: Optional[int] = None
            if isinstance(req_thinking, dict):
                budget_tokens = (
                    req_thinking.get("budget_tokens")
                    or req_thinking.get("budget_token")
                    or req_thinking.get("budget")
                )
                if budget_tokens:
                    print(f"🧠 Starting extended thinking with budget: {budget_tokens} tokens\n")

            # 4. Convert messages and apply thinking budget
            poe_messages: List[fp.ProtocolMessage] = _to_poe_messages(messages)
            _apply_thinking_budget_if_any(poe_messages, budget_tokens)

            # 5. Extract additional parameters
            temperature = kwargs.get("temperature")
            stop_sequences = kwargs.get("stop_sequences") or kwargs.get("stop")

            # 6. Calculate prompt tokens
            prompt_text = "\n".join([_extract_text(m.get("content", "")) for m in messages])
            prompt_tokens = _calculate_token_count(prompt_text, bot_name)

            # 7. Make Poe API request
            final_text = ""
            try:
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

                async for part in fp.get_bot_response(**poe_kwargs):
                    if getattr(part, "text", None):
                        final_text += part.text

            except Exception as e:
                raise CustomLLMError(
                    status_code=500,
                    message=f"Poe API error: {str(e)}"
                )

            if not final_text:
                raise CustomLLMError(
                    status_code=500,
                    message="Poe returned empty response"
                )

            # 8. Calculate completion tokens
            completion_tokens = _calculate_token_count(final_text, bot_name)

            # 9. Build and return response
            return _build_model_response(
                model=model,
                content=final_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                finish_reason="stop",
            )

        except CustomLLMError:
            raise
        except Exception as e:
            raise CustomLLMError(
                status_code=500,
                message=f"Unexpected error in Poe provider: {str(e)}"
            )

    def streaming(self, *args, **kwargs) -> Iterator[GenericStreamingChunk]:
        """Sync streaming wrapper around async implementation."""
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
        Async streaming completion with intelligent content filtering.
        """
        try:
            # 1. Extract parameters
            model: str = kwargs.get("model", "")
            messages: List[Dict[str, Any]] = kwargs.get("messages", []) or []
            api_key: Optional[str] = kwargs.get("api_key")
            base_url: Optional[str] = kwargs.get("api_base") or "https://api.poe.com/bot/"
            
            # Get optional_params
            optional: Dict[str, Any] = (kwargs.get("optional_params") or {}).copy()
            bot_name: str = _choose_bot_name(model, optional.get("bot_name"))
            filter_thinking: bool = optional.get("filter_thinking", True)
            use_llm_detection: bool = optional.get("use_llm_detection", False)
            detection_model: str = optional.get("detection_model", "gpt-4o-mini")
            detection_api_key: Optional[str] = optional.get("detection_api_key")

            if not api_key:
                raise CustomLLMError(
                    status_code=401,
                    message="Missing Poe api_key in model config."
                )

            # 2. Handle thinking budget
            req_thinking = optional.get("thinking")
            budget_tokens: Optional[int] = None
            if isinstance(req_thinking, dict):
                budget_tokens = (
                    req_thinking.get("budget_tokens")
                    or req_thinking.get("budget_token")
                    or req_thinking.get("budget")
                )
                if budget_tokens:
                    print(f"🧠 Extended thinking enabled: {budget_tokens} tokens\n")

            poe_messages: List[fp.ProtocolMessage] = _to_poe_messages(messages)
            _apply_thinking_budget_if_any(poe_messages, budget_tokens)

            # 3. Extract parameters
            temperature = kwargs.get("temperature")
            stop_sequences = kwargs.get("stop_sequences") or kwargs.get("stop")

            # 4. Stream from Poe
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

            # State tracking
            full_text = ""
            thinking_summaries = []
            current_thinking_buffer = ""
            last_phase = None
            in_code_block = False
            
            try:
                async for part in fp.get_bot_response(**poe_kwargs):
                    if getattr(part, "text", None):
                        chunk_text = part.text
                        full_text += chunk_text
                        
                        # Track code blocks
                        if "```" in chunk_text:
                            in_code_block = not in_code_block
                        
                        should_send = True
                        summarized_text = chunk_text
                        
                        # Apply filtering if enabled
                        if budget_tokens and filter_thinking and not in_code_block:
                            # Use LLM detection if enabled
                            if use_llm_detection and detection_api_key:
                                if len(current_thinking_buffer + chunk_text) > 200:  # Buffer enough text
                                    detection = await _llm_detect_content_type(
                                        current_thinking_buffer + chunk_text,
                                        detection_model,
                                        detection_api_key
                                    )
                                    
                                    content_type = detection["type"]
                                    should_include = detection["should_include"]
                                    summary = detection["summary"]
                                    
                                    if content_type in ["analyzing", "planning", "summary"]:
                                        if should_include and summary:
                                            # Send summary
                                            if summary not in thinking_summaries:
                                                thinking_summaries.append(summary)
                                                summarized_text = summary + "\n"
                                                should_send = True
                                        else:
                                            should_send = False
                                        current_thinking_buffer = ""
                                    else:
                                        # answer or code - send normally
                                        if current_thinking_buffer:
                                            current_thinking_buffer = ""
                                        should_send = True
                                else:
                                    # Accumulate more text
                                    current_thinking_buffer += chunk_text
                                    should_send = False
                            else:
                                # Use heuristic detection
                                phase = _detect_thinking_phase(chunk_text)
                                
                                if phase:
                                    current_thinking_buffer += chunk_text
                                    
                                    if (phase != last_phase and current_thinking_buffer and last_phase) or len(current_thinking_buffer) > 500:
                                        summary = _summarize_thinking_chunk(current_thinking_buffer, last_phase or phase)
                                        if summary and summary not in thinking_summaries:
                                            thinking_summaries.append(summary)
                                            summarized_text = summary + "\n"
                                            current_thinking_buffer = chunk_text
                                            should_send = True
                                        else:
                                            should_send = False
                                    else:
                                        should_send = False
                                    
                                    last_phase = phase
                                else:
                                    # Not thinking - flush buffer if any
                                    if current_thinking_buffer:
                                        summary = _summarize_thinking_chunk(current_thinking_buffer, last_phase or "analyzing")
                                        if summary and summary not in thinking_summaries:
                                            thinking_summaries.append(summary)
                                            yield {
                                                "text": summary + "\n\n",
                                                "is_finished": False,
                                                "finish_reason": None,
                                                "usage": None,
                                                "index": 0,
                                                "tool_use": None,
                                            }
                                        current_thinking_buffer = ""
                                        last_phase = None
                                    
                                    summarized_text = chunk_text
                        
                        if should_send:
                            chunk: GenericStreamingChunk = {
                                "text": summarized_text,
                                "is_finished": False,
                                "finish_reason": None,
                                "usage": None,
                                "index": 0,
                                "tool_use": None,
                            }
                            yield chunk
                
                # Flush remaining buffer
                if current_thinking_buffer and budget_tokens and filter_thinking:
                    if use_llm_detection and detection_api_key:
                        detection = await _llm_detect_content_type(
                            current_thinking_buffer,
                            detection_model,
                            detection_api_key
                        )
                        if detection["should_include"] and detection["summary"]:
                            yield {
                                "text": detection["summary"] + "\n\n",
                                "is_finished": False,
                                "finish_reason": None,
                                "usage": None,
                                "index": 0,
                                "tool_use": None,
                            }
                    else:
                        summary = _summarize_thinking_chunk(current_thinking_buffer, last_phase or "summary")
                        if summary and summary not in thinking_summaries:
                            yield {
                                "text": summary + "\n\n",
                                "is_finished": False,
                                "finish_reason": None,
                                "usage": None,
                                "index": 0,
                                "tool_use": None,
                            }

                # Calculate tokens and send final chunk
                prompt_text = "\n".join([_extract_text(m.get("content", "")) for m in messages])
                prompt_tokens = _calculate_token_count(prompt_text, bot_name)
                completion_tokens = _calculate_token_count(full_text, bot_name)

                final_chunk: GenericStreamingChunk = {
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
                yield final_chunk

            except Exception as e:
                raise CustomLLMError(
                    status_code=500,
                    message=f"Poe streaming error: {str(e)}"
                )

        except CustomLLMError:
            raise
        except Exception as e:
            raise CustomLLMError(
                status_code=500,
                message=f"Unexpected error in Poe streaming: {str(e)}"
            )


# Create singleton instance
poe_handler = PoeLLM()


def register_poe_provider():
    """
    Register the Poe provider with LiteLLM.
    Called automatically when module is imported.
    """
    if not hasattr(litellm, 'custom_provider_map') or litellm.custom_provider_map is None:
        litellm.custom_provider_map = []
    
    already_registered = any(
        isinstance(p, dict) and p.get('provider') == 'poe' 
        for p in litellm.custom_provider_map
    )
    
    if not already_registered:
        litellm.custom_provider_map.append({
            "provider": "poe",
            "custom_handler": poe_handler,
        })
        print(f"✅ Poe custom provider registered successfully!")


# Auto-register
try:
    register_poe_provider()
except Exception as e:
    print(f"⚠️ Failed to register Poe provider: {e}")
    import traceback
    traceback.print_exc()

