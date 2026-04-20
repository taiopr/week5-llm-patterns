"""
Tests for streaming agent and context management.
"""
import time
from streaming_agent import run_streaming_agent, SYSTEM_PROMPT
from context_manager import (
    SlidingWindowManager,
    SummarisationManager,
    SmartTruncationManager,
    estimate_conversation_tokens
)


# ── Test 1: Basic streaming ──────────────────────────────

def test_basic_streaming():
    """Verify tokens stream visibly rather than appearing all at once."""
    print("\n" + "="*60)
    print("TEST 1: Basic streaming")
    print("="*60)
    print("Watch tokens appear one by one:\n")
    print("Assistant: ", end="", flush=True)

    history = []
    _, history = run_streaming_agent(
        user_message="Tell me three interesting facts about Barcelona in one sentence each.",
        conversation_history=history,
        verbose=False
    )

    print(f"\n\nHistory length: {len(history)} messages")


# ── Test 2: Streaming with tool use ─────────────────────

def test_streaming_with_tools():
    """Verify tool calls work correctly in streaming mode."""
    print("\n" + "="*60)
    print("TEST 2: Streaming with tool use")
    print("="*60)

    history = []

    questions = [
        "What's the weather in Tokyo right now?",
        "What is 847 multiplied by 23?",
        "What's the weather in London, and convert that temperature to Fahrenheit.",
    ]

    for q in questions:
        print(f"\nQ: {q}")
        print("A: ", end="", flush=True)
        _, history = run_streaming_agent(
            user_message=q,
            conversation_history=history,
            verbose=True
        )
        print("\n" + "-"*40)


# ── Test 3: Context window — sliding window ──────────────

def test_sliding_window():
    """Verify sliding window drops old messages correctly."""
    print("\n" + "="*60)
    print("TEST 3: Sliding window context management")
    print("="*60)

    manager = SlidingWindowManager(max_turns=3)
    history = []

    # Simulate 6 turns (12 messages)
    for i in range(1, 7):
        history.append({"role": "user", "content": f"Question {i}: What is {i} + {i}?"})
        history.append({"role": "assistant", "content": f"Answer {i}: {i + i}"})

    print(f"Before trim: {len(history)} messages")
    trimmed = manager.trim(history)
    print(f"After trim: {len(trimmed)} messages")

    # Verify we kept the last 3 turns (6 messages)
    assert len(trimmed) == 6, f"Expected 6 messages, got {len(trimmed)}"

    # Verify the kept messages are the most recent ones
    assert trimmed[0]["content"] == "Question 4: What is 4 + 4?"
    print("✓ Sliding window: correct messages retained")


# ── Test 4: Context window — token estimation ────────────

def test_token_estimation():
    """Verify token estimation is reasonable."""
    print("\n" + "="*60)
    print("TEST 4: Token estimation")
    print("="*60)

    # Build a realistic conversation
    history = []
    for i in range(5):
        history.append({
            "role": "user",
            "content": f"What is the weather in city number {i}?"
        })
        history.append({
            "role": "assistant",
            "content": f"The weather in city {i} is currently 20°C with clear skies."
        })

    tokens = estimate_conversation_tokens(history, SYSTEM_PROMPT)
    print(f"5-turn conversation estimated tokens: {tokens}")

    # Sanity check — 5 turns should be between 200-2000 tokens
    assert 200 < tokens < 2000, f"Token estimate {tokens} seems wrong"
    print("✓ Token estimation: within expected range")


# ── Test 5: Smart truncation ─────────────────────────────

def test_smart_truncation():
    """Verify smart truncation strips tool results before dropping messages."""
    print("\n" + "="*60)
    print("TEST 5: Smart truncation")
    print("="*60)

    # Set a very low token limit to force truncation
    manager = SmartTruncationManager(
        max_tokens=500,
        always_keep_turns=2,
        system_prompt=SYSTEM_PROMPT
    )

    # Build a history with tool results (verbose)
    history = []
    for i in range(5):
        history.append({"role": "user", "content": f"Question {i}"})
        history.append({
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": f"tool_{i}",
                "name": "get_weather",
                "input": {"location": "Barcelona"}
            }]
        })
        history.append({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": f"tool_{i}",
                "content": "{'temperature': 20, 'conditions': 'clear sky'} " * 20
            }]
        })
        history.append({
            "role": "assistant",
            "content": f"The weather in Barcelona is 20°C and clear."
        })

    tokens_before = estimate_conversation_tokens(history, SYSTEM_PROMPT)
    print(f"Before truncation: {len(history)} messages, ~{tokens_before} tokens")

    trimmed = manager.trim(history)
    tokens_after = estimate_conversation_tokens(trimmed, SYSTEM_PROMPT)
    print(f"After truncation: {len(trimmed)} messages, ~{tokens_after} tokens")

    assert tokens_after <= 500, f"Expected ≤500 tokens, got {tokens_after}"
    print("✓ Smart truncation: within token budget")


# ── Test 6: Multi-turn streaming conversation ────────────

def test_multi_turn_streaming():
    """Full multi-turn conversation with streaming and context management."""
    print("\n" + "="*60)
    print("TEST 6: Multi-turn streaming conversation")
    print("="*60)

    manager = SmartTruncationManager(
        max_tokens=80000,
        always_keep_turns=5,
        system_prompt=SYSTEM_PROMPT
    )

    history = []

    turns = [
        "What's the weather in Barcelona right now?",
        "What will it be like there this week?",
        "Convert the current temperature to Fahrenheit.",
        "What is Anthropic?",
        "What is 15% of the temperature in Celsius you just told me?",
    ]

    for turn in turns:
        print(f"\nYou: {turn}")
        print("Assistant: ", end="", flush=True)

        _, history = run_streaming_agent(
            user_message=turn,
            conversation_history=history,
            context_manager=manager,
            verbose=False
        )

        tokens = estimate_conversation_tokens(history, SYSTEM_PROMPT)
        print(f"\n  [Context: {len(history)} messages, ~{tokens} tokens]")


# ── Run all tests ────────────────────────────────────────

if __name__ == "__main__":
    print("STREAMING AGENT TESTS")
    print("=" * 60)

    # Unit tests first — no API calls
    test_sliding_window()
    test_token_estimation()
    test_smart_truncation()

    print("\n" + "="*60)
    print("Unit tests passed. Running API tests...")
    print("="*60)

    # API tests — streaming responses
    test_basic_streaming()
    test_streaming_with_tools()
    test_multi_turn_streaming()

    print("\n" + "="*60)
    print("All tests complete.")

if __name__ == "__main__":
    print("STREAMING AGENT TESTS")
    print("=" * 60)

    # Unit tests first — no API calls
    test_sliding_window()
    test_token_estimation()
    test_smart_truncation()

    print("\n" + "="*60)
    print("Unit tests passed. Running API tests...")
    print("="*60)

    test_basic_streaming()
    test_streaming_with_tools()
    test_multi_turn_streaming()

    print("\n" + "="*60)
    print("All tests complete.")