import hashlib
import unicodedata
from collections import Counter

import regex


EMAIL_PATTERN = regex.compile(
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
)

PHONE_PATTERN = regex.compile(
    r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"
)

PRIVATE_KEY_PATTERN = regex.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
)

SECRET_PATTERN = regex.compile(
    r"""(?i)(?:api_key|api_secret|password|access_token)\s*[:=]\s*["'][^"'\n]{12,}["']"""
)

EMOJI_PATTERN = regex.compile(
    r"\p{Extended_Pictographic}"
    r"(?:\uFE0F|\p{Emoji_Modifier})?"
    r"(?:\u200D\p{Extended_Pictographic}"
    r"(?:\uFE0F|\p{Emoji_Modifier})?)*"
)

RESERVED_PATTERN = regex.compile(
    r"<\|(?:pad|bos|eos|system|user|assistant|end)\|>"
)

WORD_PATTERN = regex.compile(
    r"\p{L}[\p{L}\p{M}\p{N}]*"
)


def fingerprint(text):

    normalized = unicodedata.normalize(
        "NFC", text
    )

    normalized = regex.sub(
        r"\s+", " ", normalized
    ).strip().casefold()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def normalize_emoji(text, max_emojis=8):

    count = 0

    def replace(match):

        nonlocal count

        count += 1

        if count <= max_emojis:
            return match.group()

        return ""

    return EMOJI_PATTERN.sub(
        replace,
        text
    )


def repetition_ratio(text):

    words = WORD_PATTERN.findall(
        text.casefold()
    )

    if len(words) < 30:
        return 0.0

    ngrams = list(
        zip(
            words,
            words[1:],
            words[2:],
            words[3:]
        )
    )

    if not ngrams:
        return 0.0

    counts = Counter(ngrams)

    repeated = sum(
        count - 1
        for count in counts.values()
        if count > 1
    )

    return repeated / len(ngrams)


def clean_document(
    text,
    category="general",
    min_chars=50,
    max_chars=100000
):

    if not isinstance(text, str):
        return None, "invalid_type"

    text = unicodedata.normalize(
        "NFC", text
    )

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\x00", "")
    text = text.replace("\ufeff", "")

    text = text.strip("\n")

    if not text.strip():
        return None, "empty"

    if len(text) < min_chars:
        return None, "too_short"

    if len(text) > max_chars:
        return None, "too_long"

    if PRIVATE_KEY_PATTERN.search(text):
        return None, "private_key"

    if SECRET_PATTERN.search(text):
        return None, "possible_secret"

    if RESERVED_PATTERN.search(text):
        return None, "reserved_token"

    if "\ufffd" in text:
        return None, "invalid_unicode"

    is_code = category == "programming"

    if not is_code:

        text = EMAIL_PATTERN.sub(
            "[EMAIL]", text
        )

        text = PHONE_PATTERN.sub(
            "[PHONE]", text
        )

        text = regex.sub(
            r"[ \t]+", " ", text
        )

        text = regex.sub(
            r"\n{3,}", "\n\n", text
        )

        if category == "conversation":

            text = normalize_emoji(
                text,
                max_emojis=8
            )

        if repetition_ratio(text) > 0.40:
            return None, "repetitive_text"

        letters = sum(
            char.isalpha()
            for char in text
        )

        if (
            category != "mathematics"
            and letters / max(len(text), 1) < 0.20
        ):
            return None, "low_letter_ratio"

    return text, "accepted"