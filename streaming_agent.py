"""
Streaming agent with context window management.
Tokens print as they arrive — production-realistic UX.
"""
import json
import sys
import time
from anthropic import Anthropic
from dotenv import load_dotenv
import os

# Import tools from yesterday
from tools.calculator import calculate, CALCULATOR_TOOL
from tools.web_search import web_search, WEB_SEARCH_TOOL
from tools.weather import get_weather, get_forecast, WEATHER_TOOL, FORECAST_TOOL

# Import context managers
from context_manager import (
    SmartTruncationManager,
    SummarisationManager,
    SlidingWindowManager,
    estimate_conversation_tokens
)

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

ALL_TOOLS = [WEATHER_TOOL, FORECAST_TOOL, CALCULATOR_TOOL, WEB_SEARCH_TOOL]

SYSTEM_PROMPT = """
You are a capable assistant with access to four tools:
get_weather, get_forecast, calculate, and web_search.

Use the appropriate tool for each question.
For weather: use get_weather (current) or get_forecast (future).
For math: always use calculate.
For facts and research: use web_search.
For conversational questions: answer directly.

Today's date context will be provided when relevant.
"""

def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Same dispatcher as yesterday — never raises."""
    try:
        if tool_name == "get_weather":
            result = get_weather(
                location=tool_input["location"],
                units=tool_input.get("units", "celsius")
            )
        elif tool_name == "get_forecast":
            result = get_forecast(
                location=tool_input["location"],
                days=tool_input.get("days", 3)
            )
        elif tool_name == "calculate":
            result = calculate(expression=tool_input["expression"])
        elif tool_name == "web_search":
            result = web_search(
                query=tool_input["query"],
                num_results=tool_input.get("num_results", 3)
            )
        else:
            result = {"error": f"Unknown tool: {tool_name}"}

        return json.dumps(result)

    except Exception as e:
        return json.dumps({
            "error": str(e),
            "tool": tool_name,
            "error_type": type(e).__name__
        })
    
def stream_response(
    messages: list,
    tools: list,
    system: str,
    print_tokens: bool = True
) -> tuple[str, list]:
    """
    Stream a response from the model.
    Prints tokens as they arrive.
    Handles tool use in the stream.

    Returns:
        (final_text, tool_calls) where tool_calls is a list of
        {name, input, id} dicts for any tool calls made.
    """
    final_text = ""
    tool_calls = []
    current_tool_call = None
    current_tool_input_json = ""

    # Use streaming context manager
    with client.messages.stream(
        model="claude-opus-4-6",
        max_tokens=2000,
        system=system,
        tools=tools,
        messages=messages
    ) as stream:

        # Iterate over raw stream events
        for event in stream:
            event_type = event.type

            # ── Text delta: new tokens arriving ──────────
            if event_type == "content_block_delta":
                delta = event.delta

                if delta.type == "text_delta":
                    # New text token arrived
                    chunk = delta.text
                    final_text += chunk

                    if print_tokens:
                        # Print immediately without newline
                        # flush=True forces output even without newline
                        print(chunk, end="", flush=True)

                elif delta.type == "input_json_delta":
                    # Tool call argument chunk arriving
                    # Tool inputs stream as partial JSON strings
                    current_tool_input_json += delta.partial_json

            # ── Content block start ───────────────────────
            elif event_type == "content_block_start":
                block = event.content_block

                if block.type == "tool_use":
                    # Model is starting a tool call
                    current_tool_call = {
                        "id": block.id,
                        "name": block.name,
                        "input": {}
                    }
                    current_tool_input_json = ""

                    if print_tokens:
                        print(f"\n\n  [Calling tool: {block.name}]", flush=True)

            # ── Content block stop ────────────────────────
            elif event_type == "content_block_stop":
                # A content block finished streaming
                if current_tool_call is not None:
                    # Parse the accumulated JSON for this tool call
                    try:
                        if current_tool_input_json:
                            current_tool_call["input"] = json.loads(
                                current_tool_input_json
                            )
                    except json.JSONDecodeError as e:
                        print(f"\n  [Warning] Could not parse tool input: {e}")
                        current_tool_call["input"] = {}

                    tool_calls.append(current_tool_call)
                    current_tool_call = None
                    current_tool_input_json = ""

            # ── Message stop ──────────────────────────────
            elif event_type == "message_stop":
                if print_tokens and final_text:
                    print()  # Final newline after streamed text

    return final_text, tool_calls

def run_streaming_agent(
    user_message: str,
    conversation_history: list,
    context_manager=None,
    max_iterations: int = 10,
    verbose: bool = True
) -> tuple[str, list]:
    """
    Full agent loop with streaming and context management.

    Args:
        user_message:         The user's input
        conversation_history: Full conversation so far (modified in place)
        context_manager:      Optional context management strategy
        max_iterations:       Max tool call rounds
        verbose:              Print execution trace

    Returns:
        (final_answer, updated_conversation_history)
    """
    # Add user message to history
    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    # Apply context management if configured
    if context_manager is not None:
        if hasattr(context_manager, 'trim'):
            conversation_history = context_manager.trim(conversation_history)
        elif hasattr(context_manager, 'should_summarise'):
            if context_manager.should_summarise(conversation_history, SYSTEM_PROMPT):
                conversation_history = context_manager.summarise(
                    conversation_history, SYSTEM_PROMPT
                )

    iteration = 0
    final_answer = ""

    while iteration < max_iterations:
        iteration += 1

        if verbose:
            token_estimate = estimate_conversation_tokens(
                conversation_history, SYSTEM_PROMPT
            )
            print(f"\n[Iteration {iteration} | ~{token_estimate} tokens]")

        # Stream the response
        final_text, tool_calls = stream_response(
            messages=conversation_history,
            tools=ALL_TOOLS,
            system=SYSTEM_PROMPT,
            print_tokens=True
        )

        if tool_calls:
            # Model made tool calls — build the assistant message
            # with both any text and the tool_use blocks
            assistant_content = []

            if final_text:
                assistant_content.append({
                    "type": "text",
                    "text": final_text
                })

            for tc in tool_calls:
                assistant_content.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["name"],
                    "input": tc["input"]
                })

            conversation_history.append({
                "role": "assistant",
                "content": assistant_content
            })

            # Execute all tools and collect results
            tool_results = []
            for tc in tool_calls:
                if verbose:
                    print(f"\n  [Executing: {tc['name']}({json.dumps(tc['input'])})]")

                result = execute_tool(tc["name"], tc["input"])
                result_data = json.loads(result)

                if verbose:
                    if "error" in result_data:
                        print(f"  [ERROR] {result_data['error']}")
                    else:
                        print(f"  [OK] Tool completed")

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tc["id"],
                    "content": result,
                    "is_error": "error" in result_data
                })

            conversation_history.append({
                "role": "user",
                "content": tool_results
            })

        else:
            # No tool calls — this is the final answer
            conversation_history.append({
                "role": "assistant",
                "content": final_text
            })
            final_answer = final_text
            break

    if not final_answer:
        final_answer = "Maximum iterations reached without a final answer."

    return final_answer, conversation_history

def run_interactive_session(context_strategy: str = "smart"):
    """
    Interactive streaming conversation with context management.

    context_strategy options:
        "sliding"    - keep last N turns
        "summary"    - summarise when too long
        "smart"      - smart truncation (recommended)
        "none"       - no management (will eventually hit limits)
    """
    # Choose context manager
    if context_strategy == "sliding":
        context_manager = SlidingWindowManager(max_turns=10)
        strategy_name = "Sliding Window (last 10 turns)"
    elif context_strategy == "summary":
        context_manager = SummarisationManager(max_tokens=50000)
        strategy_name = "Summarisation (50k token limit)"
    elif context_strategy == "smart":
        context_manager = SmartTruncationManager(
            max_tokens=80000,
            always_keep_turns=5,
            system_prompt=SYSTEM_PROMPT,
            tool_definitions=ALL_TOOLS
        )
        strategy_name = "Smart Truncation (80k token limit)"
    else:
        context_manager = None
        strategy_name = "No management"

    conversation_history = []

    print(f"\n{'='*60}")
    print(f"Streaming Agent — {strategy_name}")
    print(f"Type 'quit' to exit | 'history' to see turns | 'tokens' for count")
    print(f"{'='*60}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEnding session.")
            break

        if not user_input:
            continue

        if user_input.lower() in ["quit", "exit", "q"]:
            print("Ending session.")
            break

        if user_input.lower() == "history":
            print(f"\nConversation history: {len(conversation_history)} messages")
            for i, msg in enumerate(conversation_history):
                role = msg["role"]
                content = msg["content"]
                if isinstance(content, str):
                    preview = content[:60]
                else:
                    preview = str(content)[:60]
                print(f"  [{i}] {role}: {preview}...")
            continue

        if user_input.lower() == "tokens":
            tokens = estimate_conversation_tokens(
                conversation_history, SYSTEM_PROMPT
            )
            print(f"\nEstimated tokens in current context: {tokens}")
            continue

        print("\nAssistant: ", end="", flush=True)

        _, conversation_history = run_streaming_agent(
            user_message=user_input,
            conversation_history=conversation_history,
            context_manager=context_manager,
            verbose=False  # Clean output for interactive mode
        )

        print()  # Spacing between turns

if __name__ == "__main__":
    import sys

    # Default to smart context management
    strategy = "smart"

    # Allow override from command line
    if len(sys.argv) > 1:
        strategy = sys.argv[1]
        if strategy not in ["sliding", "summary", "smart", "none"]:
            print(f"Unknown strategy: {strategy}")
            print("Options: sliding, summary, smart, none")
            sys.exit(1)

    run_interactive_session(context_strategy=strategy)