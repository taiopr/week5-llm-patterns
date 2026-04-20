"""
Advanced tool use patterns.
Demonstrates: parallel tool calls, error handling, tool result formatting.
"""
import json
from anthropic import Anthropic
from tool_use import (
    get_weather, get_forecast,
    WEATHER_TOOL, FORECAST_TOOL,
    execute_tool
)
from dotenv import load_dotenv
import os

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


def process_tool_calls(response, conversation_history: list, tools: list) -> str:
    """
    Generic tool call processor.
    Handles single and parallel tool calls.
    Returns final text response.
    """
    system_prompt = (
        "You are a helpful weather assistant with access to real-time data."
    )

    while response.stop_reason == "tool_use":
        # Add assistant response to history
        conversation_history.append({
            "role": "assistant",
            "content": response.content
        })

        # Collect all tool calls from this response
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"  Calling: {block.name}({json.dumps(block.input)})")
                try:
                    result = execute_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result
                    })
                except Exception as e:
                    # Tool errors are sent back as error results
                    # The model can then decide how to handle the failure
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps({"error": str(e)}),
                        "is_error": True
                    })

        # Send all results back
        conversation_history.append({
            "role": "user",
            "content": tool_results
        })

        response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=1000,
            system=system_prompt,
            tools=tools,
            messages=conversation_history
        )

    # Extract final text
    return "".join(
        block.text for block in response.content
        if hasattr(block, "text")
    )


def ask(question: str) -> str:
    """Single question with full tool loop."""
    tools = [WEATHER_TOOL, FORECAST_TOOL]
    history = [{"role": "user", "content": question}]

    response = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=1000,
        system="You are a helpful weather assistant with access to real-time data.",
        tools=tools,
        messages=history
    )

    return process_tool_calls(response, history, tools)


if __name__ == "__main__":
    questions = [
        "Compare the weather right now in Barcelona and Tokyo.",
        "I'm planning a trip to Amsterdam next week — what should I pack?",
        "Is it a good day to go hiking near London?",
    ]

    for q in questions:
        print(f"\nQ: {q}")
        print("-" * 50)
        answer = ask(q)
        print(f"A: {answer}")
        print()