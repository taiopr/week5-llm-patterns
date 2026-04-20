# Week 5 — Production LLM Patterns

A collection of Python implementations covering the core patterns
needed to build production-quality LLM applications.
Built during a structured transition from Houdini FX/TD work
into AI integration and Solutions Engineering.

---

## What's in this folder

| File | Purpose |
|------|---------|
| `productivity_agent.py` | Main portfolio piece — complete streaming agent |
| `streaming_agent.py` | Streaming implementation with context management |
| `agent.py` | Four-tool agent with edge case handling |
| `structured_outputs.py` | Reliable JSON extraction with Pydantic validation |
| `system_prompts.py` | System prompt architecture patterns |
| `context_manager.py` | Three context window management strategies |
| `tool_use.py` | Weather tool with function calling |
| `streaming_test.py` | Test suite for streaming and context management |
| `agent_test.py` | Edge case tests for the four-tool agent |
| `test_outputs.py` | Structured output reliability tests |

### Tools (`tools/` folder)

| File | What it does |
|------|-------------|
| `weather.py` | Fetches real-time weather via Open-Meteo API (no key needed) |
| `calculator.py` | Safe mathematical expression evaluator with restricted eval |
| `web_search.py` | Web search mock for testing agent routing logic |
| `date_calculator.py` | Date arithmetic using actual system date |

---

## The Portfolio Agent

`productivity_agent.py` is the complete demonstration piece.
It combines every pattern from the week into one coherent system.

### What it does

A streaming conversational agent that answers questions using
three real tools. Responses stream token by token. Conversation
history persists across turns with automatic context management.
All errors are handled gracefully — the agent never crashes.

### Architecture

1. User sends a message
2. Context manager trims history if over token budget
3. Streaming API call opens — tokens print to terminal as they arrive
4. If the model requests a tool — execute it, send the result back, go to step 3
5. When the model produces a final text response — add to history
6. Wait for next user input

### The three tools

**get_weather**
Fetches current weather conditions from Open-Meteo's free API.
No API key required. Converts city names to coordinates via
geopy, then fetches temperature, conditions, wind, humidity,
and precipitation probability.

Error handling: unknown locations return a clean error message.
The agent explains the failure and asks for clarification.

**calculate**
Evaluates mathematical expressions using Python's eval() with
a restricted namespace. Only mathematical functions are available
— no imports, no file access, no system calls.

Security: two-layer protection. A blocklist rejects dangerous
patterns before eval runs. A restricted namespace
(`{"__builtins__": {}}`) ensures only explicitly allowed
functions (sqrt, log, sin, cos, etc.) can execute.

Error handling: division by zero, invalid syntax, and large
exponents all return clean error messages the agent can explain.

**calculate_date**
Performs date arithmetic using the actual system date — solving
the LLM date knowledge problem. LLMs guess the current date
from training data, which is always wrong by months or years.
This tool always uses `datetime.date.today()`.

Operations: today, day_of_week, days_between, add_days,
days_until, days_since.

Error handling: past dates for days_until, future dates for
days_since, and unparseable date strings all return specific
error messages.

### Key patterns demonstrated

**Streaming:** Uses `client.messages.stream()` with event-type
handling. Text deltas print immediately with `flush=True`.
Tool argument JSON accumulates across `input_json_delta` events
and parses on `content_block_stop`.

**Context management:** `SmartTruncationManager` runs before
each turn. Strips tool results from old messages first (highest
token cost, lowest information value). Drops old message pairs
if still over budget. Always preserves the most recent 5 turns.

**Error handling:** Tool dispatcher wraps all calls in
try/except. Returns JSON error strings rather than raising.
Model receives error as tool_result and explains it naturally.
`is_error: True` flag signals failed tool calls to the API.

**Conversation memory:** Full history maintained across turns.
The agent correctly references values from earlier turns
(e.g. "multiply the temperature you just told me by 2.5").

---

## Setup

### Prerequisites

- Python 3.10+
- Anthropic API key

### Install

```bash
pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env
```

### Run the portfolio agent

```bash
python productivity_agent.py
```

### Run tests

```bash
# Unit tests only (no API calls)
python -m pytest streaming_test.py -k "sliding or token or truncation" -v

# Full test suite
python streaming_test.py
python agent_test.py
```

---

## Concepts covered this week

| Concept | Where implemented |
|---------|------------------|
| Structured outputs with Pydantic | `structured_outputs.py` |
| JSON extraction and retry logic | `structured_outputs.py` |
| System prompt architecture | `system_prompts.py` |
| Tool use / function calling | `tool_use.py`, `agent.py` |
| Tool dispatcher pattern | `agent.py`, `productivity_agent.py` |
| Parallel tool calls | `agent.py` |
| Edge case handling | `agent_test.py` |
| Streaming responses | `streaming_agent.py` |
| Context window management | `context_manager.py` |
| Sliding window strategy | `context_manager.py` |
| Summarisation strategy | `context_manager.py` |
| Smart truncation strategy | `context_manager.py` |
| Complete production agent | `productivity_agent.py` |

---

## Notes

The web search tool (`tools/web_search.py`) uses a mock database
rather than a real search API. In production, replace the
`web_search()` function body with a call to any search API
(SerpAPI, Bing, Brave) — the tool definition and dispatcher
remain identical.

All API keys are loaded from `.env` via python-dotenv.
Never committed to version control. See `.env.example` for
required variables.