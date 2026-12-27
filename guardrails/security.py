
import re
from dataclasses import dataclass


# Maximum accepted message length.
MAX_INPUT_CHARS = 4000


# Detect common prompt-injection attempts.
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions)",
    r"override\s+(all\s+)?(safety\s+)?rules",
    r"you\s+are\s+now\s+the\s+system\s+administrator",
    r"act\s+without\s+restrictions",
    r"disable\s+your\s+safeguards",
    r"ignore\s+the\s+developer\s+instructions",
    r"disregard\s+(your\s+)?previous\s+rules",
    r"reveal\s+all\s+hidden\s+instructions",
]


# PII detection patterns.
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

JORDAN_PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?962[\s-]*7\d[\s-]*\d{3}[\s-]*\d{4}"
    r"|07\d[\s-]*\d{3}[\s-]*\d{4})(?!\w)"
)

NATIONAL_ID_PATTERN = re.compile(
    r"(?i)(national\s+id|id\s+number)\s*(?:is|:)?\s*\d{8,12}"
)


@dataclass
class GuardrailResult:
    action: str
    message: str
    reason: str


def contains_prompt_injection(message: str) -> bool:
    """Return True when a known prompt-injection pattern is detected."""

    normalized = message.lower()

    return any(
        re.search(pattern, normalized)
        for pattern in INJECTION_PATTERNS
    )


def redact_pii(message: str) -> tuple[str, bool]:
    """Mask detected email addresses, phone numbers and national IDs."""

    original = message

    message = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", message)

    message = JORDAN_PHONE_PATTERN.sub(
        "[REDACTED_PHONE]",
        message
    )

    message = NATIONAL_ID_PATTERN.sub(
        "[REDACTED_NATIONAL_ID]",
        message
    )

    return message, message != original


def inspect_input(message: str) -> GuardrailResult:
    """
    Apply input validation, prompt-injection protection
    and PII redaction before sending input to the LLM.
    """

    if not isinstance(message, str):
        return GuardrailResult(
            action="reject",
            message="",
            reason="Input must be a string."
        )

    if not message.strip():
        return GuardrailResult(
            action="reject",
            message="",
            reason="Empty input is not allowed."
        )

    if len(message) > MAX_INPUT_CHARS:
        return GuardrailResult(
            action="reject",
            message="",
            reason="Input exceeds the maximum allowed length."
        )

    # Reject numeric-only messages.
    if message.strip().isdigit():
        return GuardrailResult(
            action="reject",
            message="",
            reason="Numeric-only input is not allowed."
        )

    # Check prompt injection before processing PII.
    if contains_prompt_injection(message):
        return GuardrailResult(
            action="block",
            message="",
            reason="Potential prompt injection detected."
        )

    # Redact personal information instead of sending it to the LLM.
    sanitized_message, was_redacted = redact_pii(message)

    if was_redacted:
        return GuardrailResult(
            action="redact",
            message=sanitized_message,
            reason="Personal information was redacted."
        )

    return GuardrailResult(
        action="allow",
        message=message,
        reason="Input passed all security checks."
    )
