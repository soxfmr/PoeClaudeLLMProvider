from typing import List, Tuple

import random

import pytest

from src.poe_provider import ToolCall, _consume_stream_buffer


def _process_chunks(chunks: List[str]) -> Tuple[List[str], List[ToolCall]]:
    """
    Helper that mirrors the streaming loop: accumulate chunk text,
    run through _consume_stream_buffer, and collect emitted text/tool blocks.
    """
    buffer = ""
    plain_outputs: List[str] = []
    tool_calls: List[ToolCall] = []

    for chunk in chunks:
        buffer += chunk
        plain, tools, buffer = _consume_stream_buffer(buffer)
        plain_outputs.extend([p for p in plain if p])
        tool_calls.extend(tools)

    if buffer:
        plain, tools, buffer = _consume_stream_buffer(buffer)
        plain_outputs.extend([p for p in plain if p])
        tool_calls.extend(tools)
        assert buffer == ""

    return plain_outputs, tool_calls


def test_consume_stream_buffer_handles_split_tool_json():
    """
    The model can emit the tool JSON across multiple SSE chunks. The parser should
    buffer until the JSON is complete, then emit it as a ToolCall while leaving the
    surrounding text in the plain output stream.
    """
    chunks = [
        "I'll help you replace the insertion sort with quicksort in sort.cpp. ",
        "Let me first read the file to see the current implementation.\n\n{\"",
        "type\": \"tool_use\", \"id\": \"call_001\", \"name\": \"Read\", \"",
        "input\": {\"file_path\": \"sort.cpp\"}}",
    ]

    plain_outputs, tool_calls = _process_chunks(chunks)

    assert "".join(plain_outputs) == (
        "I'll help you replace the insertion sort with quicksort in sort.cpp. "
        "Let me first read the file to see the current implementation.\n\n"
    )

    assert len(tool_calls) == 1
    tool_call = tool_calls[0]
    assert tool_call.id == "call_001"
    assert tool_call.name == "Read"
    assert tool_call.input == {"file_path": "sort.cpp"}


def test_consume_stream_buffer_preserves_incomplete_json_for_next_chunk():
    """
    If the buffer ends with a partial JSON object, _consume_stream_buffer should
    leave it in the remainder so the next chunk can complete it.
    """
    partial_chunk = '{"type": "tool_use", "id": "call_partial"'
    plain, tools, remainder = _consume_stream_buffer(partial_chunk)

    assert plain == []
    assert tools == []
    # The remainder should still include the opening brace so that the next chunk
    # can continue filling it in.
    assert remainder == partial_chunk

    # Append the rest of the JSON and ensure it now produces a ToolCall.
    next_chunk = ', "name": "Echo", "input": {"message": "hi"}}'
    plain2, tools2, remainder2 = _consume_stream_buffer(remainder + next_chunk)
    assert plain2 == []
    assert len(tools2) == 1
    tc = tools2[0]
    assert tc.id == "call_partial"
    assert tc.name == "Echo"
    assert tc.input == {"message": "hi"}
    assert remainder2 == ""


def test_consume_stream_buffer_handles_extreme_fragmentation():
    """
    Even if the JSON is broken into tiny fragments (e.g., `"`, `ty`, `pe"`, `tool_`, `_use`),
    the parser must wait until the full object is present before emitting a ToolCall.
    """
    prefix = (
        "I'll help you replace the insertion sort with quicksort in sort.cpp. "
        "Let me first read the file to see the current implementation.\n\n"
    )
    tool_json = (
        '{"type": "tool_use", "id": "call_002", "name": "Write", '
        '"input": {"file_path": "sort.cpp", "content": "updated"}}'
    )

    payload = prefix + tool_json
    chunk_sizes = [1, 2, 3, 1, 2, 4, 1, 2]  # repeat to simulate irregular fragmentation

    chunks: List[str] = []
    idx = 0
    while idx < len(payload):
        size = chunk_sizes[len(chunks) % len(chunk_sizes)]
        chunks.append(payload[idx:idx + size])
        idx += size

    plain_outputs, tool_calls = _process_chunks(chunks)

    assert "".join(plain_outputs) == prefix
    assert len(tool_calls) == 1
    tool_call = tool_calls[0]
    assert tool_call.id == "call_002"
    assert tool_call.name == "Write"
    assert tool_call.input == {"file_path": "sort.cpp", "content": "updated"}


def test_consume_stream_buffer_randomized_fragments():
    """
    Fuzz the streaming parser by mixing plain text before/after the tool JSON and
    splitting the full response at random indices 1000 times.
    """
    rng = random.Random(2025)
    prefix = "Intro text before calling the tool.\n"
    suffix = "\nPost-call commentary explaining the next steps."
    tool_json = (
        '{"type": "tool_use", "id": "call_fuzz", "name": "Analyze", '
        '"input": {"target": "sort.cpp", "detail": "full"}}'
    )
    full_payload = prefix + tool_json + suffix

    for _ in range(1000):
        num_splits = rng.randint(1, min(40, len(full_payload) - 1))
        split_points = sorted(rng.sample(range(1, len(full_payload)), num_splits))

        chunks: List[str] = []
        last_idx = 0
        for idx in split_points:
            chunks.append(full_payload[last_idx:idx])
            last_idx = idx
        chunks.append(full_payload[last_idx:])

        plain_outputs, tool_calls = _process_chunks(chunks)

        assert "".join(plain_outputs) == prefix + suffix
        assert len(tool_calls) == 1
        tc = tool_calls[0]
        assert tc.id == "call_fuzz"
        assert tc.name == "Analyze"
        assert tc.input == {"target": "sort.cpp", "detail": "full"}
