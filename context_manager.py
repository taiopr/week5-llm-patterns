"""
Context window management for LLM conversations.
Three strategies: sliding window, summarisation, smart truncation.
"""
import json
from anthropic import Anthropic
from dotenv import load_dotenv
import os

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


# ── Token estimation ─────────────────────────────────────

def estimate_tokens(text: str) -> int:
    """
    Rough token count estimate.
    Rule of thumb: 1 token ≈ 4 characters in English.
    Not exact — use Anthropic's token counting API for precision.
    """
    return len(text) // 4


def estimate_message_tokens(message: dict) -> int:
    """Estimate tokens for a single message dict."""
    content = message.get("content", "")

    if isinstance(content, str):
        return estimate_tokens(content) + 4  # +4 for role overhead

    if isinstance(content, list):
        total = 4  # role overhead
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    total += estimate_tokens(block.get("text", ""))
                elif block.get("type") == "tool_use":
                    total += estimate_tokens(json.dumps(block.get("input", {})))
                    total += estimate_tokens(block.get("name", ""))
                elif block.get("type") == "tool_result":
                    total += estimate_tokens(str(block.get("content", "")))
        return total

    return 4


def estimate_conversation_tokens(
    messages: list,
    system_prompt: str = "",
    tool_definitions: list = None
) -> int:
    """
    Estimate total tokens for a full API request.
    Includes system prompt, tools, and all messages.
    """
    total = estimate_tokens(system_prompt)

    if tool_definitions:
        for tool in tool_definitions:
            total += estimate_tokens(json.dumps(tool))

    for message in messages:
        total += estimate_message_tokens(message)

    return total


# ── Strategy 1: Sliding window ───────────────────────────

class SlidingWindowManager:
    """
    Keep only the last N turns of conversation.
    Simplest strategy. Loses early context.
    Best for: simple assistants where recent context is all that matters.
    """

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        # A "turn" is one user message + one assistant response = 2 messages
        self.max_messages = max_turns * 2

    def trim(self, messages: list) -> list:
        """Return trimmed message list."""
        if len(messages) <= self.max_messages:
            return messages

        trimmed = messages[-self.max_messages:]
        print(f"  [Context] Sliding window: kept last {len(trimmed)} messages "
              f"(dropped {len(messages) - len(trimmed)})")
        return trimmed

    def should_trim(self, messages: list) -> bool:
        return len(messages) > self.max_messages


# ── Strategy 2: Summarisation ────────────────────────────

class SummarisationManager:
    """
    When conversation exceeds token limit, summarise old turns.
    Replace old messages with a summary message.
    Preserves the gist of early conversation.
    Best for: long conversations where broad context matters.
    """

    def __init__(
        self,
        max_tokens: int = 50000,
        summarise_threshold: float = 0.7
    ):
        """
        max_tokens: trigger summarisation above this token count
        summarise_threshold: summarise oldest X% of messages when triggered
        """
        self.max_tokens = max_tokens
        self.summarise_threshold = summarise_threshold

    def should_summarise(
        self,
        messages: list,
        system_prompt: str = ""
    ) -> bool:
        tokens = estimate_conversation_tokens(messages, system_prompt)
        return tokens > self.max_tokens

    def summarise(
        self,
        messages: list,
        system_prompt: str = ""
    ) -> list:
        """
        Summarise the oldest portion of the conversation.
        Keep recent messages intact.
        """
        if not self.should_summarise(messages, system_prompt):
            return messages

        # Determine how many messages to summarise
        n_to_summarise = int(len(messages) * self.summarise_threshold)
        # Always summarise in pairs (user + assistant)
        n_to_summarise = (n_to_summarise // 2) * 2

        messages_to_summarise = messages[:n_to_summarise]
        messages_to_keep = messages[n_to_summarise:]

        print(f"  [Context] Summarising {n_to_summarise} messages...")

        # Build a readable conversation to summarise
        conversation_text = ""
        for msg in messages_to_summarise:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, str):
                conversation_text += f"{role.upper()}: {content}\n\n"
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        conversation_text += f"{role.upper()}: {block['text']}\n\n"

        # Ask the LLM to summarise
        summary_response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=500,
            messages=[{
                "role": "user",
                "content": (
                    f"Summarise this conversation concisely. "
                    f"Capture the key topics, decisions, and facts discussed. "
                    f"Be brief — 3-5 sentences maximum.\n\n"
                    f"{conversation_text}"
                )
            }]
        )

        summary_text = summary_response.content[0].text

        # Replace old messages with a summary message
        summary_message = {
            "role": "user",
            "content": f"[Earlier conversation summary: {summary_text}]"
        }

        # Add a placeholder assistant acknowledgment
        summary_ack = {
            "role": "assistant",
            "content": "I understand the earlier context."
        }

        new_messages = [summary_message, summary_ack] + messages_to_keep

        tokens_before = estimate_conversation_tokens(messages, system_prompt)
        tokens_after = estimate_conversation_tokens(new_messages, system_prompt)

        print(f"  [Context] Summarised: {tokens_before} → {tokens_after} tokens")
        return new_messages


# ── Strategy 3: Smart truncation ────────────────────────

class SmartTruncationManager:
    """
    Sophisticated context management:
    - Always keep system prompt and tool definitions
    - Always keep the most recent N turns intact
    - Summarise or drop older turns based on token budget
    - Remove tool results from old turns (they're verbose)
    Best for: production agents with complex tool use.
    """

    def __init__(
        self,
        max_tokens: int = 80000,
        always_keep_turns: int = 5,
        system_prompt: str = "",
        tool_definitions: list = None
    ):
        self.max_tokens = max_tokens
        self.always_keep_turns = always_keep_turns
        self.always_keep_messages = always_keep_turns * 2
        self.system_prompt = system_prompt
        self.tool_definitions = tool_definitions or []

    def _strip_tool_results(self, message: dict) -> dict:
        """
        Remove tool result content from a message.
        Replaces verbose tool results with a placeholder.
        Reduces tokens while preserving conversation structure.
        """
        if message["role"] != "user":
            return message

        content = message.get("content", "")
        if not isinstance(content, list):
            return message

        new_content = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                # Replace full tool result with truncated placeholder
                new_content.append({
                    "type": "tool_result",
                    "tool_use_id": block.get("tool_use_id", ""),
                    "content": "[tool result removed for context management]"
                })
            else:
                new_content.append(block)

        return {**message, "content": new_content}

    def trim(self, messages: list) -> list:
        """
        Intelligently trim the conversation to fit within token budget.
        """
        current_tokens = estimate_conversation_tokens(
            messages, self.system_prompt, self.tool_definitions
        )

        if current_tokens <= self.max_tokens:
            return messages

        print(f"  [Context] Smart truncation: {current_tokens} tokens > "
              f"{self.max_tokens} limit")

        # Split into always-keep and potentially-trim
        recent_messages = messages[-self.always_keep_messages:]
        old_messages = messages[:-self.always_keep_messages]

        if not old_messages:
            print("  [Context] Warning: cannot trim further — recent messages fill budget")
            return recent_messages

        # Step 1: Strip tool results from old messages
        stripped_old = [self._strip_tool_results(m) for m in old_messages]
        candidate = stripped_old + recent_messages
        tokens = estimate_conversation_tokens(
            candidate, self.system_prompt, self.tool_definitions
        )

        print(f"  [Context] After stripping tool results: {tokens} tokens")

        if tokens <= self.max_tokens:
            return candidate

        # Step 2: Drop old messages entirely until within budget
        while stripped_old and tokens > self.max_tokens:
            # Drop oldest pair (user + assistant)
            stripped_old = stripped_old[2:]
            candidate = stripped_old + recent_messages
            tokens = estimate_conversation_tokens(
                candidate, self.system_prompt, self.tool_definitions
            )

        print(f"  [Context] After dropping old messages: {tokens} tokens, "
              f"{len(candidate)} messages remaining")

        return candidate

    def should_trim(self, messages: list) -> bool:
        tokens = estimate_conversation_tokens(
            messages, self.system_prompt, self.tool_definitions
        )
        return tokens > self.max_tokens