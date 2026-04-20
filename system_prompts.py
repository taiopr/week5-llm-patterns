"""
System prompt architecture examples.
Each shows a different pattern and explains why it works.
"""
from anthropic import Anthropic
from dotenv import load_dotenv
import os

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


ROLE_ONLY = "You are a support ticket classifier."
# Too vague. Model has too much freedom.
# Will produce inconsistent output across calls.


ROLE_AND_CONSTRAINTS = """
You are a support ticket classifier.

You classify support requests into exactly one of three categories:
billing, technical, or general.

You never use any other category. You never explain your reasoning
unless asked. You respond only with the classification.
"""
# Better. Constraints reduce variance.
# But still no output format specified.


ROLE_CONSTRAINTS_FORMAT = """
You are a support ticket classifier for a SaaS company.

CLASSIFICATION RULES:
- billing: anything involving payments, charges, refunds, invoices, pricing
- technical: anything involving bugs, errors, login issues, performance, features
- general: anything else

OUTPUT FORMAT:
Return only a JSON object with these exact fields:
- category: string (billing, technical, or general)
- confidence: float between 0.0 and 1.0
- priority: string (low, medium, high)
- summary: string, one sentence maximum
- suggested_action: string, what the support team should do

Do not include any text outside the JSON object.
Do not use markdown formatting.
"""
# Good. Role, rules, and format all specified.
# Minimum for production use.


PRODUCTION_CLASSIFIER = """
You are an intelligent support ticket classifier for Acme SaaS.

CONTEXT:
You process incoming support requests and classify them to route
them to the correct team. Accuracy is critical — misclassification
delays resolution and frustrates customers.

CLASSIFICATION RULES:
- billing: payments, charges, refunds, invoices, pricing, subscriptions
- technical: bugs, errors, crashes, login failures, performance issues,
  missing features, API errors, integration failures
- general: general questions, feedback, feature requests, account setup,
  onboarding, anything that does not fit billing or technical

PRIORITY RULES:
- high: service down, data loss, payment failure, security issue
- medium: feature broken, login issues, billing discrepancy
- low: general questions, minor issues, feedback

CONFIDENCE:
- 0.9-1.0: clear, unambiguous classification
- 0.7-0.9: likely correct but some ambiguity
- 0.5-0.7: uncertain, may need human review
- below 0.5: escalate to human

OUTPUT:
Return only a valid JSON object. No markdown, no explanation.
Required fields: category, confidence, priority, summary, suggested_action

EXAMPLE OUTPUT:
{"category": "billing", "confidence": 0.95, "priority": "high",
"summary": "Customer charged twice in March",
"suggested_action": "Verify charge in Stripe and issue refund if confirmed"}
"""
# Production ready. Context, rules, edge cases, examples all defined.


def compare_prompts():
    test_input = "I was charged twice this month and I am very upset"

    prompts = {
        "Role only": ROLE_ONLY,
        "Role + constraints": ROLE_AND_CONSTRAINTS,
        "Full production": PRODUCTION_CLASSIFIER
    }

    print("Same input, different system prompts:\n")
    print(f"Input: '{test_input}'\n")
    print("=" * 60)

    for name, system in prompts.items():
        response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=500,
            system=system,
            messages=[{"role": "user", "content": test_input}]
        )
        print(f"\n[{name}]")
        print(response.content[0].text[:300])
        print("-" * 40)


if __name__ == "__main__":
    compare_prompts()