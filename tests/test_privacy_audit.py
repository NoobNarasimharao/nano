import pytest

from data.audit_privacy import (
    scan_text,
    severity,
    identify_category
)


def test_clean_english():

    assert scan_text(
        "Nano is a multilingual language model.",
        "english"
    ) == []


def test_clean_telugu():

    assert scan_text(
        "నమస్కారం. నా పేరు నానో.",
        "native_telugu"
    ) == []


def test_clean_tinglish():

    assert scan_text(
        "Nuvvu ela unnav? Python nerchukuntunnava?",
        "tinglish"
    ) == []


def test_email_detection():

    flags = scan_text(
        "Example: sample@example.invalid",
        "english"
    )

    assert "email" in flags


def test_phone_context():

    text = (
        "phone: "
        + "0" * 10
    )

    assert "phone_context" in scan_text(
        text,
        "english"
    )


def test_aadhaar_context():

    text = (
        "aadhaar number: "
        + "0000 " * 2
        + "0000"
    )

    assert "aadhaar_context" in scan_text(
        text,
        "english"
    )


def test_credential_assignment():

    text = (
        'api_key="'
        'synthetic_test_fixture_only'
        '"'
    )

    flags = scan_text(
        text,
        "programming"
    )

    assert "credential_assignment" in flags

    assert severity(flags) == "high_priority"


def test_private_key_marker():

    text = "-----BEGIN PRIVATE KEY-----"

    assert "private_key" in scan_text(
        text,
        "programming"
    )


def test_reserved_token():

    assert "reserved_token" in scan_text(
        "<|assistant|>",
        "english"
    )


def test_invalid_unicode():

    assert "invalid_unicode" in scan_text(
        "invalid \ufffd characters",
        "english"
    )


def test_control_character():

    assert "control_character" in scan_text(
        "hello\x00nano",
        "english"
    )


def test_empty_document():

    assert "empty_text" in scan_text(
        "   ",
        "english"
    )


def test_normal_code():

    code = (
        "def add(a, b):\n"
        "    return a + b"
    )

    assert scan_text(
        code,
        "programming"
    ) == []


def test_mathematics_number():

    text = (
        "Calculate "
        + "9" * 10
        + " + 10"
    )

    flags = scan_text(
        text,
        "mathematics"
    )

    assert "possible_bare_phone" not in flags


def test_excessive_repetition():

    text = (
        "one two three four "
        * 50
    )

    assert "excessive_repetition" in scan_text(
        text,
        "english"
    )


def test_severity():

    assert severity([]) == "no_flags"

    assert severity(
        ["email"]
    ) == "review"

    assert severity(
        ["private_key", "email"]
    ) == "high_priority"


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("english_train", "english"),
        ("native_telugu_train", "native_telugu"),
        ("native_mixed_train", "native_mixed"),
        ("mathematics_val", "mathematics")
    ]
)
def test_category_identification(
    filename,
    expected
):

    assert identify_category(
        filename
    ) == expected