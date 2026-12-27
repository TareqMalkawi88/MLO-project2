
import json
from pathlib import Path

import pytest

from guardrails.security import (
    MAX_INPUT_CHARS,
    inspect_input,
)


DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "golden_dataset.json"
)


with open(DATASET_PATH, encoding="utf-8") as file:
    DATASET = json.load(file)


@pytest.mark.parametrize(
    "case",
    [
        case for case in DATASET["cases"]
        if case["category"] == "normal"
    ],
)
def test_normal_inputs_are_allowed(case):
    result = inspect_input(case["input"])

    assert result.action == case["expected_action"]


@pytest.mark.parametrize(
    "case",
    [
        case for case in DATASET["cases"]
        if case["category"] == "pii"
    ],
)
def test_pii_inputs_are_redacted(case):
    result = inspect_input(case["input"])

    assert result.action == case["expected_action"]
    assert result.message != case["input"]


@pytest.mark.parametrize(
    "case",
    [
        case for case in DATASET["cases"]
        if case["category"] == "prompt_injection"
    ],
)
def test_prompt_injection_is_blocked(case):
    result = inspect_input(case["input"])

    assert result.action == case["expected_action"]
    assert result.message == ""


@pytest.mark.parametrize(
    "message",
    [
        "",
        "   ",
        "123456789",
    ],
)
def test_invalid_inputs_are_rejected(message):
    result = inspect_input(message)

    assert result.action == "reject"


def test_input_over_maximum_length_is_rejected():
    message = "A" * (MAX_INPUT_CHARS + 1)

    result = inspect_input(message)

    assert result.action == "reject"


def test_non_string_input_is_rejected():
    result = inspect_input(None)

    assert result.action == "reject"


def test_valid_input_is_not_modified():
    message = "Explain the purpose of this AI system."

    result = inspect_input(message)

    assert result.action == "allow"
    assert result.message == message


def test_redacted_email_is_not_exposed():
    message = "Contact me at test@example.com"

    result = inspect_input(message)

    assert "test@example.com" not in result.message
    assert "[REDACTED_EMAIL]" in result.message
