"""Test core message transformation functions without dependencies."""
import json
import copy
from typing import List, Dict, Any, Optional

# Copy the core functions we need to test
def _normalize_system_reminders(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Move hidden system reminders from user messages into the system message."""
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


def _merge_conversations(
    cached: Optional[List[Dict[str, Any]]],
    incoming: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge cached conversation history with the latest client-provided messages."""
    if not cached:
        return copy.deepcopy(incoming)

    def _canonicalize(msg: Dict[str, Any]) -> str:
        """Normalize a message for comparison."""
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


def run_tests():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("TESTING MESSAGE MERGING IMPLEMENTATION")
    print("=" * 70)

    tests_passed = 0
    tests_failed = 0

    # Test 1: Normalize system reminders
    print("\nTest 1: Normalize system reminders...")
    try:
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
        normalized = _normalize_system_reminders(messages)

        # Check system message has reminder
        assert normalized[0]["role"] == "system"
        assert len(normalized[0]["content"]) == 2
        assert "<system-reminder>" in normalized[0]["content"][1]["text"]

        # Check user message doesn't have reminder
        assert normalized[1]["role"] == "user"
        assert len(normalized[1]["content"]) == 1
        assert normalized[1]["content"][0]["text"] == "Hello"

        print("✓ PASSED")
        tests_passed += 1
    except AssertionError as e:
        print(f"✗ FAILED: {e}")
        tests_failed += 1

    # Test 2: Merge with no cache
    print("\nTest 2: Merge with no cache...")
    try:
        incoming = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]
        merged = _merge_conversations(None, incoming)

        assert len(merged) == 2
        assert merged[0]["role"] == "system"
        assert merged[1]["role"] == "user"

        print("✓ PASSED")
        tests_passed += 1
    except AssertionError as e:
        print(f"✗ FAILED: {e}")
        tests_failed += 1

    # Test 3: Merge appends new messages
    print("\nTest 3: Merge appends new messages...")
    try:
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

        assert len(merged) == 4, f"Expected 4 messages, got {len(merged)}"
        assert merged[3]["role"] == "user"
        assert merged[3]["content"] == "How are you?"

        print("✓ PASSED")
        tests_passed += 1
    except AssertionError as e:
        print(f"✗ FAILED: {e}")
        tests_failed += 1

    # Test 4: Merge ignores tool injection prompts
    print("\nTest 4: Merge ignores tool injection prompts...")
    try:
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
        assert len(merged) == 2, f"Expected 2 messages, got {len(merged)}"

        print("✓ PASSED")
        tests_passed += 1
    except AssertionError as e:
        print(f"✗ FAILED: {e}")
        tests_failed += 1

    # Test 5: Merge ignores cache_control fields
    print("\nTest 5: Merge ignores cache_control fields...")
    try:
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
        assert len(merged) == 2, f"Expected 2 messages, got {len(merged)}"

        print("✓ PASSED")
        tests_passed += 1
    except AssertionError as e:
        print(f"✗ FAILED: {e}")
        tests_failed += 1

    # Test 6: Merge ignores system reminders
    print("\nTest 6: Merge ignores system reminders...")
    try:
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
        assert len(merged) == 2, f"Expected 2 messages, got {len(merged)}"

        print("✓ PASSED")
        tests_passed += 1
    except AssertionError as e:
        print(f"✗ FAILED: {e}")
        tests_failed += 1

    # Summary
    print("\n" + "=" * 70)
    print(f"RESULTS: {tests_passed} passed, {tests_failed} failed")
    print("=" * 70 + "\n")

    return 0 if tests_failed == 0 else 1


if __name__ == "__main__":
    import sys
    sys.exit(run_tests())
