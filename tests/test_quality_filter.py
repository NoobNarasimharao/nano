from data.quality_filter import (
    fingerprint,
    normalize_emoji,
    repetition_ratio,
    clean_document
)


def test_fingerprint_deterministic():

    assert fingerprint("Hello Nano") == \
        fingerprint("Hello Nano")


def test_fingerprint_normalization():

    assert fingerprint("Hello   Nano") == \
        fingerprint("hello nano")


def test_empty_document():

    text, reason = clean_document("")

    assert text is None
    assert reason == "empty"


def test_short_document():

    text, reason = clean_document("Hi")

    assert text is None
    assert reason == "too_short"


def test_email_redaction():

    text, reason = clean_document(
        "Please send your project information "
        "to example@example.com for review."
    )

    assert reason == "accepted"
    assert "[EMAIL]" in text
    assert "example@example.com" not in text


def test_phone_redaction():

    text, reason = clean_document(
        "Please contact the support team "
        "using this number 9876543210."
    )

    assert reason == "accepted"
    assert "[PHONE]" in text


def test_private_key_rejected():

    text, reason = clean_document(
        "-----BEGIN PRIVATE KEY-----\n"
        + "A" * 100
    )

    assert text is None
    assert reason == "private_key"


def test_reserved_token_rejected():

    text, reason = clean_document(
        "This document contains an invalid "
        "reserved token <|assistant|>."
    )

    assert text is None
    assert reason == "reserved_token"


def test_code_indentation_preserved():

    code = (
        "def calculate_sum(numbers):\n"
        "    total = sum(numbers)\n"
        "    return total\n"
    )

    text, reason = clean_document(
        code,
        category="programming"
    )

    assert reason == "accepted"
    assert text == code.strip("\n")


def test_repetition():

    text = "hello world nano model " * 100

    assert repetition_ratio(text) > 0.40


def test_repetition_rejected():

    text, reason = clean_document(
        "hello world nano model " * 100
    )

    assert text is None
    assert reason == "repetitive_text"


def test_emoji_limit():

    text = normalize_emoji(
        "Hello " + "😊" * 20,
        max_emojis=3
    )

    assert text.count("😊") == 3


def test_telugu_preserved():

    original = (
        "తెలుగు భాష చాలా అందమైన భాష. "
        "తెలుగు భాషలో అనేక మంచి పుస్తకాలు ఉన్నాయి."
    )

    text, reason = clean_document(
        original
    )

    assert reason == "accepted"
    assert text == original


def test_tinglish_preserved():

    original = (
        "Nenu Python programming nerchukuntunnanu. "
        "Naaku machine learning kuda nerchukovali."
    )

    text, reason = clean_document(
        original
    )

    assert reason == "accepted"
    assert text == original


def test_mathematics_preserved():

    original = (
        "Let x = 10. Then x + 20 = 30. "
        "Therefore x multiplied by 2 equals 20."
    )

    text, reason = clean_document(
        original,
        category="mathematics"
    )

    assert reason == "accepted"
    assert text == original