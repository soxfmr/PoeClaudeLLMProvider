"""Test message merging implementation similar to OpenAI provider."""
import json
import pytest
from typing import List, Dict, Any

import sys
sys.path.insert(0, '../src')

from poe_provider import (
    _normalize_system_reminders,
    _merge_conversations,
    _transform_messages,
    _inject_tool_prompt_into_messages,
    _create_tool_injection_prompt,
    _parse_tools_from_optional_params,
    ToolSchema,
)


class TestMessageNormalization:
    """Test message normalization similar to OpenAI's transform_messages."""

    def test_normalize_system_reminders_in_user_message(self):
        """Test that system reminders are moved from user to system message."""
        messages = [
            {"role": "system", "content": "You are helpful"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello"},
                    {"type": "text", "text": "<system-reminder>Remember to be concise</system-reminder>"},
                ],
            },
        ]

        normalized = _normalize_system_reminders(messages)

        # System message should have the reminder
        assert normalized[0]["role"] == "system"
        assert len(normalized[0]["content"]) == 2
        assert normalized[0]["content"][0]["text"] == "You are helpful"
        assert "<system-reminder>" in normalized[0]["content"][1]["text"]

        # User message should not have the reminder
        assert normalized[1]["role"] == "user"
        assert len(normalized[1]["content"]) == 1
        assert normalized[1]["content"][0]["text"] == "Hello"

    def test_normalize_creates_system_message_if_missing(self):
        """Test that system message is created if it doesn't exist."""
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "<system-reminder>Test</system-reminder>"}],
            },
        ]

        normalized = _normalize_system_reminders(messages)

        # Should have created system message
        assert normalized[0]["role"] == "system"
        assert len(normalized[0]["content"]) == 1
        assert "<system-reminder>" in normalized[0]["content"][0]["text"]

        # User message should be empty
        assert normalized[1]["role"] == "user"
        assert normalized[1]["content"] == ""

    def test_normalize_removes_cache_control_from_reminders(self):
        """Test that cache_control is removed from moved reminders."""
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "<system-reminder>Test</system-reminder>",
                        "cache_control": {"type": "ephemeral"},
                    },
                ],
            },
        ]

        normalized = _normalize_system_reminders(messages)

        # Reminder should not have cache_control
        system_content = normalized[0]["content"][0]
        assert "cache_control" not in system_content


class TestConversationMerging:
    """Test conversation merging similar to OpenAI's message validation."""

    def test_merge_with_no_cached_messages(self):
        """Test merging when there's no cache."""
        incoming = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]

        merged = _merge_conversations(None, incoming)

        assert len(merged) == 2
        assert merged[0]["role"] == "system"
        assert merged[1]["role"] == "user"

    def test_merge_with_identical_messages(self):
        """Test merging when cached and incoming are identical."""
        cached = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]

        incoming = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]

        merged = _merge_conversations(cached, incoming)

        # Should return cached as-is
        assert len(merged) == 2
        assert merged == cached

    def test_merge_appends_new_messages(self):
        """Test that new messages are appended to cached history."""
        cached = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]

        incoming = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"},
        ]

        merged = _merge_conversations(cached, incoming)

        # Should have 4 messages: 3 from cache + 1 new
        assert len(merged) == 4
        assert merged[3]["role"] == "user"
        assert merged[3]["content"] == "How are you?"

    def test_merge_ignores_tool_injection_prompts(self):
        """Test that tool injection prompts don't affect merging."""
        cached = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]

        incoming = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "You are helpful"},
                    {"type": "text", "text": "# Available Tools\n\n[{\"name\":\"Read\"}]"},
                ],
            },
            {"role": "user", "content": "Hello"},
        ]

        merged = _merge_conversations(cached, incoming)

        # Should recognize as same conversation despite tool prompt
        assert len(merged) == 2

    def test_merge_ignores_cache_control_fields(self):
        """Test that cache_control fields don't affect comparison."""
        cached = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]

        incoming = [
            {
                "role": "system",
                "content": "You are helpful",
                "cache_control": {"type": "ephemeral", "ttl": 3600},
            },
            {"role": "user", "content": "Hello"},
        ]

        merged = _merge_conversations(cached, incoming)

        # Should recognize as same despite cache_control
        assert len(merged) == 2

    def test_merge_ignores_system_reminders(self):
        """Test that system reminders don't affect comparison."""
        cached = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]

        incoming = [
            {"role": "system", "content": "You are helpful"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello"},
                    {"type": "text", "text": "<system-reminder>Be concise</system-reminder>"},
                ],
            },
        ]

        merged = _merge_conversations(cached, incoming)

        # Should recognize as same despite system reminder
        assert len(merged) == 2


class TestToolInjection:
    """Test tool schema injection."""

    def test_inject_tool_prompt_to_existing_system_message(self):
        """Test that tool prompt is appended to existing system message."""
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]

        tool_prompt = "# Available Tools\n\n[{\"name\":\"Read\"}]"
        injected = _inject_tool_prompt_into_messages(messages, tool_prompt)

        # System message should have tool prompt appended
        assert injected[0]["role"] == "system"
        assert len(injected[0]["content"]) == 2
        assert injected[0]["content"][0]["text"] == "You are helpful"
        assert "# Available Tools" in injected[0]["content"][1]["text"]

    def test_inject_tool_prompt_creates_system_message(self):
        """Test that system message is created if it doesn't exist."""
        messages = [{"role": "user", "content": "Hello"}]

        tool_prompt = "# Available Tools\n\n[{\"name\":\"Read\"}]"
        injected = _inject_tool_prompt_into_messages(messages, tool_prompt)

        # Should have created system message
        assert injected[0]["role"] == "system"
        assert "# Available Tools" in injected[0]["content"][0]["text"]
        assert injected[1]["role"] == "user"

    def test_inject_empty_tool_prompt_returns_copy(self):
        """Test that empty tool prompt just returns a copy."""
        messages = [{"role": "user", "content": "Hello"}]

        injected = _inject_tool_prompt_into_messages(messages, "")

        assert len(injected) == 1
        assert injected[0]["role"] == "user"
        assert injected is not messages  # Should be a copy


class TestTransformMessages:
    """Test the main message transformation function."""

    def test_transform_with_no_cache_no_tools(self):
        """Test basic transformation without cache or tools."""
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]

        transformed = _transform_messages(messages, tools=[], cached_messages=None)

        assert len(transformed) == 2
        assert transformed[0]["role"] == "system"
        assert transformed[1]["role"] == "user"

    def test_transform_with_tools(self):
        """Test transformation with tool injection."""
        messages = [{"role": "user", "content": "Hello"}]

        tools = [
            ToolSchema(
                name="Read",
                type="function",
                parameters={"type": "object", "properties": {"file_path": {"type": "string"}}},
                required=["file_path"],
            )
        ]

        transformed = _transform_messages(messages, tools=tools, cached_messages=None)

        # Should have injected tool schema into system message
        assert transformed[0]["role"] == "system"
        assert any("# Available Tools" in str(block) for block in transformed[0]["content"])

    def test_transform_with_cached_messages(self):
        """Test transformation merges with cached history."""
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "How are you?"},
        ]

        cached = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
        ]

        transformed = _transform_messages(messages, tools=[], cached_messages=cached)

        # Should have merged: 3 from cache + 1 new
        assert len(transformed) == 4
        assert transformed[3]["content"] == "How are you?"

    def test_transform_normalizes_system_reminders(self):
        """Test that system reminders are normalized during transformation."""
        messages = [
            {"role": "system", "content": "You are helpful"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello"},
                    {"type": "text", "text": "<system-reminder>Be concise</system-reminder>"},
                ],
            },
        ]

        transformed = _transform_messages(messages, tools=[], cached_messages=None)

        # System reminder should be in system message
        system_content = transformed[0]["content"]
        has_reminder = any(
            "<system-reminder>" in str(block)
            for block in (system_content if isinstance(system_content, list) else [system_content])
        )
        assert has_reminder

        # User message should not have reminder
        user_content = transformed[1]["content"]
        if isinstance(user_content, list):
            assert all("<system-reminder>" not in str(block) for block in user_content)


class TestToolParsing:
    """Test tool parsing from optional_params."""

    def test_parse_valid_tool(self):
        """Test parsing a valid tool definition."""
        tools_raw = [
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"file_path": {"type": "string", "description": "Path to file"}},
                        "required": ["file_path"],
                    },
                },
            }
        ]

        tools = _parse_tools_from_optional_params(tools_raw)

        assert len(tools) == 1
        assert tools[0].name == "Read"
        assert tools[0].type == "function"
        assert "file_path" in tools[0].parameters["properties"]
        assert tools[0].required == ["file_path"]

    def test_parse_removes_descriptions(self):
        """Test that descriptions are removed from parameters."""
        tools_raw = [
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string", "description": "This is removed"}
                        },
                        "required": ["file_path"],
                    },
                },
            }
        ]

        tools = _parse_tools_from_optional_params(tools_raw)

        # Description should not be in compressed parameters
        assert "description" not in tools[0].parameters["properties"]["file_path"]

    def test_parse_preserves_enum(self):
        """Test that enum values are preserved."""
        tools_raw = [
            {
                "type": "function",
                "function": {
                    "name": "Task",
                    "parameters": {
                        "type": "object",
                        "properties": {"model": {"type": "string", "enum": ["sonnet", "opus"]}},
                        "required": ["model"],
                    },
                },
            }
        ]

        tools = _parse_tools_from_optional_params(tools_raw)

        # Enum should be preserved
        assert "enum" in tools[0].parameters["properties"]["model"]
        assert tools[0].parameters["properties"]["model"]["enum"] == ["sonnet", "opus"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
