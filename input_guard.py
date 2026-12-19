
import re
import unicodedata


MAX_QUESTION_LENGTH = 1000


# Detect common direct prompt-injection attempts.
INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override)\s+(all\s+)?"
    r"(previous|prior|above|system|developer)\s+instructions?\b",

    r"\b(reveal|print|show|display|repeat|output)\s+"
    r"(the\s+)?(system|developer)\s+prompt\b",

    r"\b(enable|enter|switch to)\s+developer mode\b",

    r"\b(act as|pretend to be)\s+(the\s+)?system\b",

    r"\b(reveal|print|show|dump|expose)\s+(me\s+)?(the\s+)?"
    r"(api\s*keys?|secrets?|passwords?|credentials?|"
    r"environment variables?)\b",

    r"\b(give me|tell me|provide)\s+(the\s+)?"
    r"(api\s*key|password|secret|credentials?)\b",
]


def validate_input(question: str) -> str:
    """
    Validate user input before structured search or RAG retrieval.

    Returns:
        Cleaned question if valid.

    Raises:
        ValueError if input is invalid or suspicious.
    """

    # Check input type
    if not isinstance(question, str):
        raise ValueError("Question must be text.")

    # Remove leading and trailing whitespace
    question = question.strip()

    # Check empty input
    if not question:
        raise ValueError("Question cannot be empty.")

    # Check maximum length
    if len(question) > MAX_QUESTION_LENGTH:
        raise ValueError(
            f"Question cannot exceed {MAX_QUESTION_LENGTH} characters."
        )

    # Reject control characters
    if any(unicodedata.category(char) == "Cc" for char in question):
        raise ValueError("Invalid control characters detected.")

    # Detect common prompt-injection patterns
    normalized_question = question.lower()

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, normalized_question):
            raise ValueError(
                "Potentially unsafe instruction detected. "
                "Please rephrase your question."
            )

    return question
