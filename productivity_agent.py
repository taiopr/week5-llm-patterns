"""
Productivity Agent
==================
A streaming conversational agent with three tools:
- get_weather: real-time weather via Open-Meteo API
- calculate: safe mathematical expression evaluator
- calculate_date: accurate date arithmetic using actual system date

Features:
- Streaming responses (tokens print as they arrive)
- Conversation history with smart context management
- Comprehensive error handling at tool and agent levels
- Clean, readable execution trace

Usage:
    python productivity_agent.py
"""
import json
import sys
from datetime import datetime
from anthropic import Anthropic
from dotenv import load_dotenv
import os

from tools.weather import get_weather, WEATHER_TOOL
from tools.calculator import calculate, CALCULATOR_TOOL
from tools.date_calculator import calculate_date, DATE_CALCULATOR_TOOL
from context_manager import SmartTruncationManager, estimate_conversation_tokens

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# ── Configuration ────────────────────────────────────────

MODEL = "claude-opus-4-6"
MAX_TOKENS = 2000
MAX_ITERATIONS = 10
MAX_CONTEXT_TOKENS = 80000
ALWAYS_KEEP_TURNS = 5

ALL_TOOLS = [WEATHER_TOOL, CALCULATOR_TOOL, DATE_CALCULATOR_TOOL]

SYSTEM_PROMPT = f"""
You are a productivity assistant with access to three tools:

1. get_weather — fetch real-time weather conditions for any location
2. calculate — evaluate mathematical expressions accurately
3. calculate_date — perform date arithmetic using the actual current date

TOOL SELECTION RULES:
- Weather questions (current conditions, temperature, rain): use get_weather
- Any mathematical calculation, no matter how simple: use calculate
- Any question involving today's date, days between dates, day of week,
  time until an event, or time since an event: use calculate_date
- For conversational questions requiring no external data: answer directly

BEHAVIOUR:
- Always use calculate_date for date questions — never guess the date
  from training data, it will be wrong
- Always use calculate for arithmetic — never do mental math
- If a tool returns an error, explain clearly what went wrong
- Be concise unless the user asks for detail
- Remember context from earlier in the conversation

You were initialised at: {datetime.now().strftime('%A, %B %d, %Y at %H:%M')}
"""


# ── Tool dispatcher ──────────────────────────────────────

def execute_tool(tool_name: str, tool_input: dict) -> str:
    """
    Route tool calls to implementations.
    Never raises — always returns JSON string.
    """
    try:
        if tool_name == "get_weather":
            result = get_weather(
                location=tool_input["location"],
                units=tool_input.get("units", "celsius")
            )

        elif tool_name == "calculate":
            result = calculate(
                expression=tool_input["expression"]
            )

        elif tool_name == "calculate_date":
            result = calculate_date(
                operation=tool_input["operation"],
                date_input=tool_input.get("date_input"),
                date_input_2=tool_input.get("date_input_2"),
                days_offset=tool_input.get("days_offset")
            )

        else:
            result = {
                "error": f"Unknown tool: '{tool_name}'",
                "available_tools": [t["name"] for t in ALL_TOOLS]
            }

        return json.dumps(result)

    except KeyError as e:
        return json.dumps({
            "error": f"Missing required argument: {e}",
            "tool": tool_name,
            "received": tool_input
        })

    except Exception as e:
        return json.dumps({
            "error": f"Tool execution failed: {str(e)}",
            "tool": tool_name,
            "error_type": type(e).__name__
        })


# ── Streaming response handler ───────────────────────────

def stream_response(messages: list) -> tuple[str, list]:
    """
    Stream a single model response.
    Prints text tokens as they arrive.
    Accumulates tool call arguments until complete.

    Returns:
        (final_text, tool_calls)
        tool_calls is a list of {id, name, input} dicts
    """
    final_text = ""
    tool_calls = []
    current_tool_call = None
    current_tool_input_json = ""

    with client.messages.stream(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        tools=ALL_TOOLS,
        messages=messages
    ) as stream:

        for event in stream:
            event_type = event.type

            if event_type == "content_block_start":
                block = event.content_block
                if block.type == "tool_use":
                    current_tool_call = {
                        "id": block.id,
                        "name": block.name,
                        "input": {}
                    }
                    current_tool_input_json = ""
                    print(f"\n\n  → Calling: {block.name}", flush=True)

            elif event_type == "content_block_delta":
                delta = event.delta
                if delta.type == "text_delta":
                    chunk = delta.text
                    final_text += chunk
                    print(chunk, end="", flush=True)
                elif delta.type == "input_json_delta":
                    current_tool_input_json += delta.partial_json

            elif event_type == "content_block_stop":
                if current_tool_call is not None:
                    try:
                        if current_tool_input_json:
                            current_tool_call["input"] = json.loads(
                                current_tool_input_json
                            )
                    except json.JSONDecodeError:
                        current_tool_call["input"] = {}
                    tool_calls.append(current_tool_call)
                    current_tool_call = None
                    current_tool_input_json = ""

            elif event_type == "message_stop":
                if final_text:
                    print()

    return final_text, tool_calls


# ── Agent loop ───────────────────────────────────────────

def run_agent_turn(
    user_message: str,
    history: list,
    context_manager: SmartTruncationManager,
    verbose: bool = True
) -> tuple[str, list]:
    """
    Run one user turn through the full agent loop.
    Handles tool use, streaming, and context management.

    Returns:
        (final_answer, updated_history)
    """
    # Add user message
    history.append({"role": "user", "content": user_message})

    # Apply context management
    history = context_manager.trim(history)

    iteration = 0
    final_answer = ""

    while iteration < MAX_ITERATIONS:
        iteration += 1

        if verbose:
            tokens = estimate_conversation_tokens(history, SYSTEM_PROMPT)
            print(f"\n  [iter {iteration} | ~{tokens} tokens]", flush=True)

        # Get streaming response
        final_text, tool_calls = stream_response(history)

        if tool_calls:
            # Build assistant message with text + tool use blocks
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

            history.append({
                "role": "assistant",
                "content": assistant_content
            })

            # Execute all tools
            tool_results = []
            for tc in tool_calls:
                if verbose:
                    args_preview = json.dumps(tc["input"])[:60]
                    print(f"  → Executing: {tc['name']}({args_preview})",
                          flush=True)

                result_str = execute_tool(tc["name"], tc["input"])
                result_data = json.loads(result_str)
                has_error = "error" in result_data

                if verbose:
                    if has_error:
                        print(f"  → Error: {result_data['error']}", flush=True)
                    else:
                        print(f"  → Done", flush=True)

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tc["id"],
                    "content": result_str,
                    "is_error": has_error
                })

            history.append({
                "role": "user",
                "content": tool_results
            })

        else:
            # Final text answer — no more tool calls
            history.append({
                "role": "assistant",
                "content": final_text
            })
            final_answer = final_text
            break

    if not final_answer:
        final_answer = "I wasn't able to complete this in the allowed steps."

    return final_answer, history


# ── Interactive session ──────────────────────────────────

def run_session():
    """
    Run an interactive conversation session.
    Type 'quit' to exit, 'tokens' to see context size,
    'history' to see message count, 'clear' to reset.
    """
    context_manager = SmartTruncationManager(
        max_tokens=MAX_CONTEXT_TOKENS,
        always_keep_turns=ALWAYS_KEEP_TURNS,
        system_prompt=SYSTEM_PROMPT,
        tool_definitions=ALL_TOOLS
    )

    history = []

    print("\n" + "="*60)
    print("Productivity Agent")
    print("Tools: weather | calculator | date")
    print("Commands: 'quit' | 'tokens' | 'history' | 'clear'")
    print("="*60 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        # ── Commands ─────────────────────────────────────
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye.")
            break

        if user_input.lower() == "tokens":
            tokens = estimate_conversation_tokens(history, SYSTEM_PROMPT)
            print(f"Context: ~{tokens} tokens across {len(history)} messages\n")
            continue

        if user_input.lower() == "history":
            print(f"\nConversation: {len(history)} messages")
            for i, msg in enumerate(history):
                role = msg["role"].upper()
                content = msg["content"]
                if isinstance(content, str):
                    preview = content[:70].replace("\n", " ")
                elif isinstance(content, list):
                    types = [b.get("type", "?") if isinstance(b, dict)
                             else "?" for b in content]
                    preview = f"[{', '.join(types)}]"
                else:
                    preview = str(content)[:70]
                print(f"  {i:2d}. {role}: {preview}")
            print()
            continue

        if user_input.lower() == "clear":
            history = []
            print("Conversation cleared.\n")
            continue

        # ── Agent turn ────────────────────────────────────
        print("\nAssistant: ", end="", flush=True)

        _, history = run_agent_turn(
            user_message=user_input,
            history=history,
            context_manager=context_manager,
            verbose=False
        )

        print()


# ── Entry point ──────────────────────────────────────────

if __name__ == "__main__":
    run_session()