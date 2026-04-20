import json
import time
from anthropic import Anthropic
from dotenv import load_dotenv
import os

# Import all tools
from tools.calculator import calculate, CALCULATOR_TOOL
from tools.web_search import web_search, WEB_SEARCH_TOOL
from tools.weather import get_weather, get_forecast, WEATHER_TOOL, FORECAST_TOOL

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# All available tools
ALL_TOOLS = [WEATHER_TOOL, FORECAST_TOOL, CALCULATOR_TOOL, WEB_SEARCH_TOOL]

def execute_tool(tool_name: str, tool_input: dict) -> str:
    """
    Route tool calls to correct implementations.
    Returns JSON string result in all cases — success or failure.
    Never raises — always returns something the model can read.
    """
    print(f"\n  [Dispatcher] Routing: {tool_name}")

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
            result = calculate(
                expression=tool_input["expression"]
            )

        elif tool_name == "web_search":
            result = web_search(
                query=tool_input["query"],
                num_results=tool_input.get("num_results", 3)
            )

        else:
            result = {
                "error": f"Unknown tool: '{tool_name}'",
                "available_tools": [t["name"] for t in ALL_TOOLS]
            }

        return json.dumps(result)

    except KeyError as e:
        # Required argument missing
        return json.dumps({
            "error": f"Missing required argument: {e}",
            "tool": tool_name,
            "provided_input": tool_input
        })

    except Exception as e:
        # Any other error — return to model so it can handle gracefully
        return json.dumps({
            "error": f"Tool execution failed: {str(e)}",
            "tool": tool_name,
            "error_type": type(e).__name__
        })
    
def run_agent(
    user_message: str,
    system_prompt: str,
    tools: list,
    max_iterations: int = 10,
    verbose: bool = True
) -> str:
    """
    Core agent loop.

    Runs until the model produces a final text response or
    max_iterations is reached (safety limit against infinite loops).

    Args:
        user_message:   The user's question or task
        system_prompt:  Instructions for the agent
        tools:          List of tool definitions available
        max_iterations: Maximum tool call rounds before forcing stop
        verbose:        Print detailed execution trace

    Returns:
        Final text response from the model
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Agent task: {user_message}")
        print(f"{'='*60}")

    messages = [{"role": "user", "content": user_message}]
    iteration = 0

    while iteration < max_iterations:
        iteration += 1

        if verbose:
            print(f"\n[Iteration {iteration}] Calling model...")

        # Call the model
        response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=2000,
            system=system_prompt,
            tools=tools,
            messages=messages
        )

        if verbose:
            print(f"[Iteration {iteration}] Stop reason: {response.stop_reason}")

        # ── End turn: model has a final answer ───────────
        if response.stop_reason == "end_turn":
            # Option A — take only the first text block
            final_text = next(
                (block.text for block in response.content if hasattr(block, "text")),
                ""
            )

            if verbose:
                print(f"\n[Final answer]\n{final_text}")

            return final_text

        # ── Tool use: model wants to call tools ──────────
        elif response.stop_reason == "tool_use":

            # Add assistant response to messages
            messages.append({
                "role": "assistant",
                "content": response.content
            })

            # Execute all tool calls in this response
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    if verbose:
                        print(f"  [Tool call] {block.name}({json.dumps(block.input)})")

                    result = execute_tool(block.name, block.input)
                    result_data = json.loads(result)

                    if verbose:
                        # Show if tool succeeded or failed
                        if "error" in result_data:
                            print(f"  [Tool ERROR] {result_data['error']}")
                        else:
                            print(f"  [Tool OK] Result received")

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                        # If tool returned an error, flag it
                        # Model can use this to decide how to handle
                        "is_error": "error" in result_data
                    })

            # Add tool results to messages
            messages.append({
                "role": "user",
                "content": tool_results
            })

        # ── Unexpected stop reason ───────────────────────
        else:
            if verbose:
                print(f"[Warning] Unexpected stop reason: {response.stop_reason}")
            break

    # Max iterations reached
    if verbose:
        print(f"\n[Warning] Max iterations ({max_iterations}) reached")

    return "I was unable to complete this task within the allowed number of steps."

AGENT_SYSTEM_PROMPT = """
You are a capable assistant with access to four tools:

1. get_weather — current weather conditions for any location
2. get_forecast — multi-day weather forecast for any location
3. calculate — mathematical expressions and computations
4. web_search — search for information on any topic

TOOL SELECTION RULES:
- For weather questions (current conditions): use get_weather
- For weather questions (future/planning): use get_forecast
- For ANY mathematical calculation: always use calculate, never do mental arithmetic
- For factual questions, research, definitions, company info: use web_search
- For conversational questions that need no external data: answer directly

BEHAVIOUR RULES:
- Always use the most appropriate tool for the task
- If a tool returns an error, explain what went wrong and try an alternative approach if possible
- If you are unsure which tool to use, use web_search as the default
- Never make up data — if you don't know and can't look it up, say so
- For complex tasks that need multiple tools, use them in the right sequence
- Be concise in your final answer unless the user asks for detail

ERROR HANDLING:
- If calculate returns an error, explain the mathematical issue to the user
- If web_search returns no relevant results, say so honestly
- If weather tools fail, tell the user the location may not be recognised
"""

def ask(question: str, verbose: bool = True) -> str:
    """Single question interface."""
    return run_agent(
        user_message=question,
        system_prompt=AGENT_SYSTEM_PROMPT,
        tools=ALL_TOOLS,
        verbose=verbose
    )

def test_tool_selection():
    """Verify the agent picks the right tool for each domain."""

    test_cases = [
        # (question, expected_tool, description)
        ("What is 847 * 23?", "calculate", "arithmetic"),
        ("What's the square root of 2025?", "calculate", "math function"),
        ("What is FastAPI?", "web_search", "tech definition"),
        ("Who founded Anthropic?", "web_search", "company info"),
        ("What's the weather in Tokyo right now?", "get_weather", "current weather"),
        ("What will it be like in Rome this week?", "get_forecast", "forecast"),
        ("What is 15% of 340?", "calculate", "percentage"),
        ("Tell me about the Python programming language", "web_search", "general info"),
    ]

    print("\n" + "="*60)
    print("TOOL SELECTION TESTS")
    print("="*60)

    results = []
    for question, expected_tool, description in test_cases:
        print(f"\n[{description}] {question}")
        print(f"Expected tool: {expected_tool}")

        # Run with verbose=False to keep output clean
        answer = ask(question, verbose=False)

        # Check execution trace — this is simplified
        # In production you'd instrument the dispatcher to track this
        print(f"Answer: {answer[:100]}...")
        results.append((question, expected_tool, answer))

    return results

if __name__ == "__main__":
    # Quick smoke test
    questions = [
        "What is 1337 * 42?",
        "What is FastAPI?",
        "What's the weather in Barcelona?",
        "What will it be like in London this week?",
        "What is the circumference of a circle with radius 7? (use pi * 2 * r)",
    ]

    for q in questions:
        print(f"\n{'='*60}")
        answer = ask(q)
        print(f"\nFinal: {answer}")

    # Interactive mode
    print("\n\nInteractive mode — type 'quit' to exit")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ["quit", "exit", "q"]:
            break
        if user_input:
            answer = ask(user_input)
            print(f"\nAgent: {answer}")