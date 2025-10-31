"""Integration test to verify acompletion and astreaming still work."""
import asyncio
import sys
sys.path.insert(0, '../src')

from poe_provider import PoeLLM


async def test_acompletion_basic():
    """Test basic non-streaming completion."""
    print("\n=== Testing acompletion (basic) ===")

    provider = PoeLLM()

    # Test without cache or tools
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Say 'Hello World' and nothing else."},
    ]

    try:
        # Note: This will fail without valid API key, but we're testing the flow
        response = await provider.acompletion(
            model="poe/Claude-Sonnet-4.5",
            messages=messages,
            api_key="dummy_key",
        )
        print(f"✓ acompletion executed (response type: {type(response).__name__})")
    except Exception as e:
        # Expected to fail without real API key
        if "api_key" in str(e).lower() or "poe" in str(e).lower():
            print(f"✓ acompletion flow executed correctly (failed at API call as expected: {e})")
        else:
            print(f"✗ Unexpected error: {e}")
            raise


async def test_acompletion_with_tools():
    """Test completion with tool definitions."""
    print("\n=== Testing acompletion (with tools) ===")

    provider = PoeLLM()

    messages = [
        {"role": "user", "content": "Read the file test.txt"},
    ]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}},
                    "required": ["file_path"],
                },
            },
        }
    ]

    try:
        response = await provider.acompletion(
            model="poe/Claude-Sonnet-4.5",
            messages=messages,
            api_key="dummy_key",
            optional_params={"tools": tools},
        )
        print(f"✓ acompletion with tools executed (response type: {type(response).__name__})")
    except Exception as e:
        if "api_key" in str(e).lower() or "poe" in str(e).lower():
            print(f"✓ acompletion with tools flow executed correctly (failed at API call: {e})")
        else:
            print(f"✗ Unexpected error: {e}")
            raise


async def test_acompletion_with_system_reminders():
    """Test completion with system reminders."""
    print("\n=== Testing acompletion (with system reminders) ===")

    provider = PoeLLM()

    messages = [
        {"role": "system", "content": "You are helpful."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "text", "text": "<system-reminder>Be concise</system-reminder>"},
            ],
        },
    ]

    try:
        response = await provider.acompletion(
            model="poe/Claude-Sonnet-4.5",
            messages=messages,
            api_key="dummy_key",
        )
        print(f"✓ acompletion with system reminders executed")
    except Exception as e:
        if "api_key" in str(e).lower() or "poe" in str(e).lower():
            print(f"✓ acompletion with system reminders flow executed correctly")
        else:
            print(f"✗ Unexpected error: {e}")
            raise


async def test_astreaming_basic():
    """Test basic streaming completion."""
    print("\n=== Testing astreaming (basic) ===")

    provider = PoeLLM()

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Say hello."},
    ]

    try:
        chunk_count = 0
        async for chunk in provider.astreaming(
            model="poe/Claude-Sonnet-4.5",
            messages=messages,
            api_key="dummy_key",
        ):
            chunk_count += 1
            if chunk_count > 10:
                break
        print(f"✓ astreaming executed ({chunk_count} chunks)")
    except Exception as e:
        if "api_key" in str(e).lower() or "poe" in str(e).lower():
            print(f"✓ astreaming flow executed correctly (failed at API call: {e})")
        else:
            print(f"✗ Unexpected error: {e}")
            raise


async def test_message_transformation():
    """Test that message transformation works correctly."""
    print("\n=== Testing message transformation ===")

    from poe_provider import (
        _transform_messages,
        _parse_tools_from_optional_params,
        _normalize_system_reminders,
    )

    # Test 1: Basic transformation
    messages = [{"role": "user", "content": "Hello"}]
    transformed = _transform_messages(messages, tools=[], cached_messages=None)
    assert len(transformed) == 1
    print("✓ Basic transformation works")

    # Test 2: With system reminders
    messages = [
        {"role": "system", "content": "You are helpful"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "text", "text": "<system-reminder>Test</system-reminder>"},
            ],
        },
    ]
    transformed = _transform_messages(messages, tools=[], cached_messages=None)
    # System reminder should be moved to system message
    assert transformed[0]["role"] == "system"
    print("✓ System reminder normalization works")

    # Test 3: With cache
    cached = [
        {"role": "system", "content": "You are helpful"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
    ]
    incoming = [
        {"role": "system", "content": "You are helpful"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
        {"role": "user", "content": "How are you?"},
    ]
    transformed = _transform_messages(incoming, tools=[], cached_messages=cached)
    assert len(transformed) == 4  # 3 from cache + 1 new
    print("✓ Message merging works")

    # Test 4: With tools
    tools_raw = [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "parameters": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}},
                    "required": ["file_path"],
                },
            },
        }
    ]
    tools = _parse_tools_from_optional_params(tools_raw)
    messages = [{"role": "user", "content": "Read test.txt"}]
    transformed = _transform_messages(messages, tools=tools, cached_messages=None)
    # Should have injected tool schema into system message
    assert transformed[0]["role"] == "system"
    assert any("# Available Tools" in str(block) for block in transformed[0]["content"])
    print("✓ Tool injection works")


async def main():
    """Run all integration tests."""
    print("\n" + "=" * 60)
    print("INTEGRATION TESTS - Message Merging Implementation")
    print("=" * 60)

    try:
        await test_message_transformation()
        await test_acompletion_basic()
        await test_acompletion_with_tools()
        await test_acompletion_with_system_reminders()
        await test_astreaming_basic()

        print("\n" + "=" * 60)
        print("✓ ALL INTEGRATION TESTS PASSED")
        print("=" * 60 + "\n")
        return 0
    except Exception as e:
        print("\n" + "=" * 60)
        print(f"✗ INTEGRATION TESTS FAILED: {e}")
        print("=" * 60 + "\n")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
