import json
from structured_outputs import call_llm_structured, TicketClassification
from system_prompts import PRODUCTION_CLASSIFIER

TEST_CASES = [
    {"input": "I was charged twice this month", "expected_category": "billing"},
    {"input": "The app crashes every time I try to export", "expected_category": "technical"},
    {"input": "What are your support hours?", "expected_category": "general"},
    {"input": "My API key stopped working after the update", "expected_category": "technical"},
    {"input": "I want to upgrade my plan", "expected_category": "billing"},
]


def run_tests():
    print("Structured Output Reliability Test")
    print("=" * 50)

    results = []

    for i, case in enumerate(TEST_CASES, 1):
        print(f"\n[{i}/{len(TEST_CASES)}] Input: {case['input'][:50]}")

        try:
            result = call_llm_structured(
                prompt=case["input"],
                schema=TicketClassification,
                system_prompt=PRODUCTION_CLASSIFIER
            )

            correct = result.category == case["expected_category"]
            results.append({
                "input": case["input"],
                "expected": case["expected_category"],
                "got": result.category,
                "correct": correct,
                "confidence": result.confidence
            })

            status = "✓" if correct else "✗"
            print(f"  {status} Expected: {case['expected_category']} | Got: {result.category} | Confidence: {result.confidence:.2f}")

        except Exception as e:
            results.append({
                "input": case["input"],
                "expected": case["expected_category"],
                "got": "ERROR",
                "correct": False,
                "error": str(e)
            })
            print(f"  ✗ ERROR: {e}")

    correct_count = sum(1 for r in results if r["correct"])
    print(f"\n{'=' * 50}")
    print(f"Results: {correct_count}/{len(TEST_CASES)} correct")
    print(f"Accuracy: {(correct_count/len(TEST_CASES))*100:.0f}%")

    with open("test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to test_results.json")


if __name__ == "__main__":
    run_tests()