import json
import re
import time
from typing import Any, Optional, Type
from pydantic import BaseModel, ValidationError
from anthropic import Anthropic
from dotenv import load_dotenv
import os

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))



# ── Naive approach — fails sometimes ────────────────────
def naive_json_call(prompt: str) -> dict:
    """
    Ask the LLM to return JSON.
    Works most of the time. Not reliable enough for production.
    """
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=300,
        messages=[{
            "role": "user",
            "content": f"{prompt}\n\nRespond with JSON only."
        }]
    )

    text = response.content[0].text

    # This will throw if the model adds any extra text
    return json.loads(text)

def extract_json(text: str) -> Optional[dict]:
    """
    Extract JSON from LLM output regardless of formatting.
    Handles: raw JSON, markdown code blocks, JSON with explanation text.
    """
    # Remove markdown code fences if present
    text = re.sub(r'```(?:json)?\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    text = text.strip()

    # Try parsing the whole thing first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find a JSON object within the text
    start = text.find('{')
    end = text.rfind('}')

    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    # Try to find a JSON array within the text
    start = text.find('[')
    end = text.rfind(']')

    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    return None

# ── Add Pydantic schema validation ────────────────────

class TicketClassification(BaseModel):
    """Schema for support ticket classification output."""
    category: str
    confidence: float
    summary: str
    priority: str
    suggested_action: str


class SentimentAnalysis(BaseModel):
    """Schema for sentiment analysis output."""
    sentiment: str
    score: float
    key_phrases: list[str]
    reasoning: str


class EntityExtraction(BaseModel):
    """Schema for entity extraction output."""
    people: list[str]
    organisations: list[str]
    locations: list[str]
    dates: list[str]
    key_topics: list[str]

# ── Build the reliable JSON caller ────────────────────

def call_llm_structured(
    prompt: str,
    schema: Type[BaseModel],
    system_prompt: str,
    max_retries: int = 3,
    retry_delay: float = 1.0
) -> BaseModel:
    """
    Call LLM and return validated structured output.
    Retries automatically on validation or extraction failure.
    """
    schema_fields = {}
    for field_name, field_info in schema.model_fields.items():
        schema_fields[field_name] = str(field_info.annotation)

    schema_str = json.dumps(schema_fields, indent=2)
    last_error = None

    for attempt in range(max_retries):
        try:
            print(f"  Attempt {attempt + 1}/{max_retries}...")

            user_message = f"""{prompt}

Return your response as a JSON object with exactly these fields:
{schema_str}

Return only the JSON object. No explanation, no markdown, no extra text."""

            response = client.messages.create(
                model="claude-opus-4-6",
                max_tokens=1000,
                system=system_prompt,
                messages=[{
                    "role": "user",
                    "content": user_message
                }]
            )

            raw_text = response.content[0].text
            print(f"  Raw response: {raw_text[:100]}...")

            parsed = extract_json(raw_text)

            if parsed is None:
                raise ValueError(f"Could not extract JSON from: {raw_text[:200]}")

            validated = schema(**parsed)
            print(f"  Validation passed.")
            return validated

        except ValidationError as e:
            last_error = f"Schema validation failed: {e}"
            print(f"  Validation error: {last_error}")

        except ValueError as e:
            last_error = f"JSON extraction failed: {e}"
            print(f"  Extraction error: {last_error}")

        except Exception as e:
            last_error = f"Unexpected error: {e}"
            print(f"  Error: {last_error}")

        if attempt < max_retries - 1:
            print(f"  Retrying in {retry_delay}s...")
            time.sleep(retry_delay)

    raise ValueError(f"Failed after {max_retries} attempts. Last error: {last_error}")

# ── Test the basic function ────────────────────

def test_ticket_classification():
    print("\n=== Ticket Classification ===")

    result = call_llm_structured(
        prompt="I was charged twice for my subscription this month and I need a refund immediately",
        schema=TicketClassification,
        system_prompt="You are a support ticket classifier. Analyse the input and classify it."
    )

    print(f"\nResult:")
    print(f"  Category:         {result.category}")
    print(f"  Confidence:       {result.confidence}")
    print(f"  Priority:         {result.priority}")
    print(f"  Summary:          {result.summary}")
    print(f"  Suggested action: {result.suggested_action}")
    return result


def test_sentiment():
    print("\n=== Sentiment Analysis ===")

    result = call_llm_structured(
        prompt="I absolutely love this product! It has completely transformed how I work.",
        schema=SentimentAnalysis,
        system_prompt="You are a sentiment analyser. Analyse the emotional tone of the input."
    )

    print(f"\nResult:")
    print(f"  Sentiment:    {result.sentiment}")
    print(f"  Score:        {result.score}")
    print(f"  Key phrases:  {result.key_phrases}")
    print(f"  Reasoning:    {result.reasoning}")
    return result


def test_entity_extraction():
    print("\n=== Entity Extraction ===")

    result = call_llm_structured(
        prompt="Apple CEO Tim Cook met with Elon Musk in San Francisco last Tuesday to discuss AI regulation.",
        schema=EntityExtraction,
        system_prompt="You are an entity extractor. Extract all named entities from the input."
    )

    print(f"\nResult:")
    print(f"  People:        {result.people}")
    print(f"  Organisations: {result.organisations}")
    print(f"  Locations:     {result.locations}")
    print(f"  Dates:         {result.dates}")
    print(f"  Key topics:    {result.key_topics}")
    return result


if __name__ == "__main__":
    test_ticket_classification()
    test_sentiment()
    test_entity_extraction()

# ── Add the native API approach ────────────────────

def call_llm_native_json(
    prompt: str,
    schema: Type[BaseModel],
    system_prompt: str
) -> BaseModel:
    """
    Use Anthropic's tool use for guaranteed structured output.
    More reliable than prompt-based approaches — model is constrained
    at the API level, not just by instructions.
    """
    schema_json = schema.model_json_schema()

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1000,
        system=system_prompt,
        messages=[{
            "role": "user",
            "content": prompt
        }],
        tools=[{
            "name": "structured_output",
            "description": "Return structured data",
            "input_schema": schema_json
        }],
        tool_choice={"type": "tool", "name": "structured_output"}
    )

    for block in response.content:
        if block.type == "tool_use":
            return schema(**block.input)

    raise ValueError("No tool use block in response")