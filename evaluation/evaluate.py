
import json
import sys
from pathlib import Path

from guardrails.security import inspect_input
from agent.agent import validate_features


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "evaluation" / "golden_dataset.json"

MINIMUM_ACCURACY = 1.0


def load_dataset():
    """Load and validate the golden dataset."""

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    cases = dataset.get("cases")

    if not isinstance(cases, list) or not cases:
        raise ValueError("Golden dataset must contain test cases.")

    return cases


def evaluate_case(case):
    """Evaluate security guardrails and prediction input validation."""

    message = case["input"]
    expected = case["expected_action"]

    # First layer: security guardrails.
    result = inspect_input(message)
    actual = result.action

    # Second layer: validate JSON prediction requests.
    if actual == "allow" and message.lstrip().startswith("{"):
        try:
            prediction_data = json.loads(message)
            validate_features(prediction_data)
        except (ValueError, TypeError, json.JSONDecodeError):
            actual = "reject"

    return {
        "id": case["id"],
        "category": case["category"],
        "expected": expected,
        "actual": actual,
        "passed": actual == expected,
    }


def run_evaluation():
    """Run the golden evaluation and enforce the quality gate."""

    cases = load_dataset()
    results = []

    print("\nAI381 Golden-set Evaluation")
    print("=" * 55)

    for case in cases:
        result = evaluate_case(case)
        results.append(result)

        status = "PASS" if result["passed"] else "FAIL"

        print(
            f"[{status}] {result['id']} | "
            f"{result['category']} | "
            f"Expected: {result['expected']} | "
            f"Actual: {result['actual']}"
        )

    total = len(results)
    passed = sum(item["passed"] for item in results)
    failed = total - passed

    accuracy = passed / total

    print("\n" + "=" * 55)
    print(f"Total cases: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Minimum required: {MINIMUM_ACCURACY:.2%}")

    report = {
        "total": total,
        "passed": passed,
        "failed": failed,
        "accuracy": accuracy,
        "minimum_accuracy": MINIMUM_ACCURACY,
        "gate": "PASSED" if accuracy >= MINIMUM_ACCURACY else "FAILED",
        "results": results,
    }

    report_path = BASE_DIR / "evaluation" / "evaluation_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print(f"\nReport saved to: {report_path}")

    if accuracy < MINIMUM_ACCURACY:
        print("\nEVALUATION GATE FAILED!")
        return 1

    print("\nEVALUATION GATE PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(run_evaluation())
