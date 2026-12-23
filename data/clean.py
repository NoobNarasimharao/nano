import re
import unicodedata

import regex


EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+"
    r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+91[- ]?)?"
    r"[6-9]\d{9}(?!\d)"
)

SECRET_PATTERN = re.compile(
    r"(?i)(?:api[_-]?key|password|"
    r"access[_-]?token|secret)"
    r"\s*[:=]\s*['\"][^'\"]{8,}['\"]"
)

TELUGU_PATTERN = regex.compile(
    r"\p{Script=Telugu}"
)

LATIN_PATTERN = regex.compile(
    r"\p{Script=Latin}"
)

LETTER_PATTERN = regex.compile(
    r"\p{L}"
)


def language_ratio(text, language):

    letters = len(
        LETTER_PATTERN.findall(text)
    )

    if language == "te":

        count = len(
            TELUGU_PATTERN.findall(text)
        )

    elif language == "en":

        count = len(
            LATIN_PATTERN.findall(text)
        )

    else:
        return 1.0

    return count / max(letters, 1)


def clean_text(
    text,
    language="en",
    min_chars=100,
    max_chars=100000
):

    if not isinstance(text, str):
        return None

    text = unicodedata.normalize(
        "NFC", text
    )

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\x00", "")
    text = text.replace("\ufeff", "")

    if not text.strip():
        return None

    if not min_chars <= len(text) <= max_chars:
        return None

    if language != "code":

        text = EMAIL_PATTERN.sub(
            "[EMAIL]", text
        )

        text = PHONE_PATTERN.sub(
            "[PHONE]", text
        )

        text = re.sub(
            r"\n{4,}", "\n\n\n", text
        )

        text = text.strip()

        threshold = (
            0.40 if language == "te"
            else 0.70
        )

        if language_ratio(
            text, language
        ) < threshold:

            return None

    else:

        if SECRET_PATTERN.search(text):
            return None

        if "-----BEGIN PRIVATE KEY-----" in text:
            return None

    return text