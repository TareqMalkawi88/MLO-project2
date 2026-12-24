import json
import math
import ollama

from agent.prediction_tool import predict_breast_cancer

MODEL = "qwen2.5:3b"

FEATURES = [
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area",
    "mean_smoothness",
    "mean_compactness",
    "mean_concavity",
    "mean_concave_points",
    "mean_symmetry",
    "mean_fractal_dimension",
]

SYSTEM_PROMPT = """
You are an English-only AI assistant for an experimental
Breast Cancer Classification system.

SYSTEM FACTS:
- This system classifies breast cancer data only.
- It does not classify any other type of cancer.
- The machine learning model requires exactly 10 numerical features.

The required features are:
1. mean_radius
2. mean_texture
3. mean_perimeter
4. mean_area
5. mean_smoothness
6. mean_compactness
7. mean_concavity
8. mean_concave_points
9. mean_symmetry
10. mean_fractal_dimension

STRICT RULES:
1. Always communicate in English.
2. Never misidentify the cancer type.
3. Never claim that the model requires more or fewer than 10 features.
4. Never invent, estimate, or guess feature values.
5. If the user wants a prediction, ask for all 10 required features.
6. Do not provide medical advice or treatment recommendations.
7. Be concise and professional.
8. Predictions are experimental and are NOT a medical diagnosis.
"""


def validate_features(arguments: dict) -> dict:
    """Validate all ten features before calling the prediction API."""

    if not isinstance(arguments, dict):
        raise ValueError("Input must be a JSON object.")

    missing = [
        name for name in FEATURES
        if name not in arguments
    ]

    extra = [
        name for name in arguments
        if name not in FEATURES
    ]

    if missing:
        raise ValueError(
            "Missing features: " + ", ".join(missing)
        )

    if extra:
        raise ValueError(
            "Unexpected features: " + ", ".join(extra)
        )

    validated = {}

    for name in FEATURES:
        value = arguments[name]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"{name} must be a numeric value."
            )

        if not math.isfinite(value):
            raise ValueError(
                f"{name} must be a finite number."
            )

        validated[name] = float(value)

    return validated


def read_user_input() -> str:
    """
    Read normal messages or JSON input.
    JSON can be entered on one line or multiple lines.
    An empty line ends an incomplete JSON input.
    """

    first_line = input("You: ").strip()

    if not first_line:
        return ""

    if not first_line.startswith("{"):
        return first_line

    lines = [first_line]

    while True:
        raw_text = "\n".join(lines)

        try:
            json.loads(raw_text)
            return raw_text

        except json.JSONDecodeError:
            if raw_text.rstrip().endswith("}"):
                raise ValueError("Invalid JSON format.")

            next_line = input()

            if not next_line.strip():
                raise ValueError("JSON input was not completed.")

            lines.append(next_line)


def format_prediction_result(result: dict) -> str:
    """Format the API result without asking the LLM to interpret it."""

    class_name = result.get("class_name", "Unknown")
    probabilities = result.get("probabilities", {})

    lines = [
        "Experimental Breast Cancer Classification Result",
        "",
        f"Prediction: {class_name.upper()}",
    ]

    if isinstance(probabilities, dict):
        lines.append("")
        lines.append("Class probabilities:")

        for label, probability in probabilities.items():
            if isinstance(probability, (int, float)):
                lines.append(
                    f"- {label}: {probability * 100:.2f}%"
                )

    lines.extend([
        "",
        "IMPORTANT: This result is experimental and is NOT a medical diagnosis.",
        "It must not be used as a substitute for professional medical evaluation."
    ])

    return "\n".join(lines)


def run_prediction(user_message: str) -> str:
    """Parse, validate, and send user-provided features to Part 1."""

    try:
        arguments = json.loads(user_message)

    except json.JSONDecodeError:
        return (
            "Please provide the 10 required features "
            "as a valid JSON object."
        )

    try:
        validated_features = validate_features(arguments)

        # Part 1 prediction tool
        result = predict_breast_cancer(validated_features)

        return format_prediction_result(result)

    except (ValueError, RuntimeError) as exc:
        return f"Prediction error: {exc}"


def run_agent(user_message: str) -> str:
    """Handle predictions or ordinary conversations."""

    # JSON input is handled deterministically by Python.
    if user_message.lstrip().startswith("{"):
        return run_prediction(user_message)

    # Qwen handles ordinary conversation only.
    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_message
            }
        ]
    )

    return response.message.content or (
        "I could not generate a response."
    )


def main():
    print("Breast Cancer Classification Agent")
    print("Model:", MODEL)
    print("Required features:", len(FEATURES))
    print("Language: English")
    print("Enter 'exit' to quit.\n")

    while True:
        try:
            user_message = read_user_input()

            if not user_message:
                continue

            if user_message.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break

            answer = run_agent(user_message)

            print(f"\nAgent: {answer}\n")

        except (ValueError, KeyboardInterrupt) as exc:
            if isinstance(exc, KeyboardInterrupt):
                print("\nInput interrupted.")
                break

            print(f"\nInput error: {exc}\n")

        except Exception as exc:
            print(f"\nUnexpected error: {exc}\n")


if __name__ == "__main__":
    main()
