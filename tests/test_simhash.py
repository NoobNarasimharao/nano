import pytest

from data.simhash import (
    normalize_text,
    extract_words,
    build_shingles,
    hash_shingle,
    fingerprint_shingles,
    simhash,
    hamming_distance,
    jaccard_similarity,
    document_jaccard,
    compare_documents,
    fingerprint_to_hex,
    fingerprint_from_hex
)


ENGLISH = (
    "Machine learning systems learn useful patterns "
    "from large collections of training examples and "
    "apply these learned patterns to previously unseen "
    "examples during the evaluation process."
)

TELUGU = (
    "తెలుగు భాష చాలా అందమైన భాష మనం ప్రతిరోజూ "
    "తెలుగులో మాట్లాడుతాము కొత్త విషయాలను నేర్చుకుంటాము "
    "విద్యార్థులు పుస్తకాలు చదివి తమ జ్ఞానాన్ని "
    "పెంచుకుంటారు మంచి విద్య ప్రతి ఒక్కరికీ "
    "ఎంతో అవసరం మరియు ఉపయోగకరంగా ఉంటుంది"
)

TINGLISH = (
    "Nenu python programming nerchukuntunnanu "
    "daily practice chesthe coding skills improve "
    "avuthayi and projects build cheyadam kuda "
    "chala easy ga untundi ani nenu anukuntunnanu"
)


def test_case_normalization():

    assert normalize_text("HELLO") == "hello"


def test_unicode_normalization():

    assert normalize_text("Cafe\u0301") == "café"


def test_english_words():

    assert extract_words(
        "Hello, world!"
    ) == ["hello", "world"]


def test_telugu_words():

    assert extract_words(
        "తెలుగు భాష"
    ) == ["తెలుగు", "భాష"]


def test_mixed_words():

    assert extract_words(
        "Python తెలుగు 123"
    ) == ["python", "తెలుగు", "123"]


def test_shingles():

    result = build_shingles(
        ["a", "b", "c", "d"],
        3
    )

    assert result[("a", "b", "c")] == 1
    assert result[("b", "c", "d")] == 1
    assert len(result) == 2


def test_repeated_shingles():

    result = build_shingles(
        ["a", "b", "a", "b"],
        2
    )

    assert result[("a", "b")] == 2


def test_invalid_shingle_size():

    with pytest.raises(ValueError):
        build_shingles(["hello"], 0)


def test_hash_deterministic():

    shingle = ("hello", "world", "python")

    assert hash_shingle(shingle) == hash_shingle(shingle)


def test_hash_range():

    result = hash_shingle(("hello",))

    assert 0 <= result < 2**64


def test_single_shingle_fingerprint():

    shingle = ("hello", "world", "python")

    result = fingerprint_shingles(
        {shingle: 1}
    )

    assert result == hash_shingle(shingle)


def test_empty_shingles():

    with pytest.raises(ValueError):
        fingerprint_shingles({})


@pytest.mark.parametrize(
    "text",
    [ENGLISH, TELUGU, TINGLISH]
)
def test_multilingual_fingerprints(text):

    result = simhash(text)

    assert result.eligible
    assert result.word_count >= 20
    assert result.fingerprint is not None


def test_short_document():

    result = simhash("hello world")

    assert not result.eligible
    assert result.fingerprint is None


def test_empty_document():

    assert not simhash("").eligible


def test_deterministic_fingerprint():

    assert simhash(ENGLISH) == simhash(ENGLISH)


def test_case_insensitive_fingerprint():

    assert (
        simhash(ENGLISH).fingerprint
        == simhash(ENGLISH.upper()).fingerprint
    )


def test_whitespace_invariance():

    modified = ENGLISH.replace(" ", "\n\t ")

    assert (
        simhash(ENGLISH).fingerprint
        == simhash(modified).fingerprint
    )


def test_hamming_zero():

    assert hamming_distance(123, 123) == 0


def test_hamming_known():

    assert hamming_distance(
        0b1010,
        0b0101
    ) == 4


def test_hamming_maximum():

    assert hamming_distance(
        0,
        (1 << 64) - 1
    ) == 64


def test_invalid_fingerprint():

    with pytest.raises(ValueError):
        hamming_distance(-1, 0)


def test_jaccard_identical():

    assert jaccard_similarity(
        {1, 2, 3},
        {1, 2, 3}
    ) == 1.0


def test_jaccard_partial():

    assert jaccard_similarity(
        {1, 2, 3},
        {2, 3, 4}
    ) == 0.5


def test_jaccard_disjoint():

    assert jaccard_similarity(
        {1, 2},
        {3, 4}
    ) == 0.0


def test_jaccard_empty():

    assert jaccard_similarity(
        set(),
        set()
    ) == 0.0


def test_document_jaccard():

    assert document_jaccard(
        ENGLISH,
        ENGLISH
    ) == 1.0


def test_identical_documents():

    result = compare_documents(
        ENGLISH,
        ENGLISH
    )

    assert result["near_duplicate"]
    assert result["hamming_distance"] == 0
    assert result["jaccard_similarity"] == 1.0


def test_unrelated_documents():

    result = compare_documents(
        ENGLISH,
        TELUGU
    )

    assert not result["near_duplicate"]


def test_ineligible_comparison():

    result = compare_documents(
        "hello",
        ENGLISH
    )

    assert not result["eligible"]
    assert not result["near_duplicate"]


def test_hex_roundtrip():

    value = (1 << 64) - 1

    encoded = fingerprint_to_hex(value)

    assert encoded == "ffffffffffffffff"
    assert fingerprint_from_hex(encoded) == value


def test_invalid_hex():

    with pytest.raises(ValueError):
        fingerprint_from_hex("invalid")


def test_zero_fingerprint():

    assert fingerprint_to_hex(0) == "0000000000000000"


def test_modified_document_jaccard():

    modified = ENGLISH + " Additional information."

    similarity = document_jaccard(
        ENGLISH,
        modified
    )

    assert 0 < similarity < 1