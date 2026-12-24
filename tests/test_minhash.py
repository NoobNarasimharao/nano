import numpy as np
import pytest

from data.minhash import (
    PRIME,
    generate_coefficients,
    hash_shingles,
    signature_from_hashes,
    minhash,
    estimate_jaccard,
    band_keys,
    shares_band,
    candidate_probability,
    signature_to_bytes,
    signature_from_bytes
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


def test_coefficients():

    a, b = generate_coefficients()

    assert a.shape == (128,)
    assert b.shape == (128,)

    assert np.all(a > 0)
    assert np.all(a < PRIME)
    assert np.all(b < PRIME)


def test_coefficients_deterministic():

    a1, b1 = generate_coefficients(
        128, 42
    )

    a2, b2 = generate_coefficients(
        128, 42
    )

    assert np.array_equal(a1, a2)
    assert np.array_equal(b1, b2)


def test_different_seeds():

    a1, _ = generate_coefficients(
        128, 42
    )

    a2, _ = generate_coefficients(
        128, 43
    )

    assert not np.array_equal(a1, a2)


def test_unique_hashes():

    hashes = hash_shingles([
        ("hello", "world"),
        ("hello", "world")
    ])

    assert hashes.size == 1


def test_vectorized_against_scalar():

    hashes = np.array(
        [1, 7, 12345, PRIME - 1],
        dtype=np.uint64
    )

    a, b = generate_coefficients(
        128, 42
    )

    expected = [
        min(
            (int(ai) * int(x) + int(bi))
            % PRIME
            for x in hashes
        )
        for ai, bi in zip(a, b)
    ]

    actual = signature_from_hashes(
        hashes
    )

    assert np.array_equal(
        actual,
        expected
    )


def test_chunk_invariance():

    hashes = np.arange(
        1000,
        dtype=np.uint64
    )

    first = signature_from_hashes(
        hashes,
        chunk_size=32
    )

    second = signature_from_hashes(
        hashes,
        chunk_size=1024
    )

    assert np.array_equal(
        first,
        second
    )


@pytest.mark.parametrize(
    "text",
    [ENGLISH, TELUGU, TINGLISH]
)
def test_multilingual_signature(text):

    result = minhash(text)

    assert result.eligible

    assert result.signature.shape == (
        128,
    )

    assert result.signature.dtype == (
        np.uint64
    )


def test_short_document():

    result = minhash("hello world")

    assert not result.eligible
    assert result.signature is None


def test_empty_document():

    assert not minhash("").eligible


def test_deterministic_signature():

    first = minhash(ENGLISH)
    second = minhash(ENGLISH)

    assert np.array_equal(
        first.signature,
        second.signature
    )


def test_case_invariance():

    first = minhash(ENGLISH)

    second = minhash(
        ENGLISH.upper()
    )

    assert np.array_equal(
        first.signature,
        second.signature
    )


def test_whitespace_invariance():

    first = minhash(ENGLISH)

    second = minhash(
        ENGLISH.replace(" ", "\n\t")
    )

    assert np.array_equal(
        first.signature,
        second.signature
    )


def test_identical_similarity():

    signature = minhash(
        ENGLISH
    ).signature

    assert estimate_jaccard(
        signature,
        signature
    ) == 1.0


def test_disjoint_similarity():

    first = np.zeros(
        128,
        dtype=np.uint64
    )

    second = np.ones(
        128,
        dtype=np.uint64
    )

    assert estimate_jaccard(
        first,
        second
    ) == 0.0


def test_partial_similarity():

    first = np.zeros(
        128,
        dtype=np.uint64
    )

    second = first.copy()
    second[:64] = 1

    assert estimate_jaccard(
        first,
        second
    ) == 0.5


def test_band_count():

    signature = minhash(
        ENGLISH
    ).signature

    assert len(
        band_keys(signature, 32)
    ) == 32


def test_identical_bands():

    signature = minhash(
        ENGLISH
    ).signature

    assert shares_band(
        signature,
        signature
    )


def test_no_matching_bands():

    first = np.zeros(
        128,
        dtype=np.uint64
    )

    second = np.ones(
        128,
        dtype=np.uint64
    )

    assert not shares_band(
        first,
        second
    )


def test_one_matching_band():

    first = np.zeros(
        128,
        dtype=np.uint64
    )

    second = np.ones(
        128,
        dtype=np.uint64
    )

    second[:4] = 0

    assert shares_band(
        first,
        second,
        bands=32
    )


def test_invalid_band_count():

    signature = minhash(
        ENGLISH
    ).signature

    with pytest.raises(ValueError):

        band_keys(
            signature,
            bands=30
        )


def test_probability_zero():

    assert candidate_probability(
        0.0
    ) == 0.0


def test_probability_one():

    assert candidate_probability(
        1.0
    ) == 1.0


def test_probability_increases():

    assert (
        candidate_probability(0.8)
        > candidate_probability(0.5)
    )


def test_serialization():

    original = minhash(
        ENGLISH
    ).signature

    payload = signature_to_bytes(
        original
    )

    assert len(payload) == 1024

    restored = signature_from_bytes(
        payload
    )

    assert np.array_equal(
        original,
        restored
    )


def test_invalid_serialization():

    with pytest.raises(ValueError):

        signature_from_bytes(
            b"invalid"
        )


def test_invalid_hashes():

    with pytest.raises(ValueError):

        signature_from_hashes(
            np.array(
                [PRIME],
                dtype=np.uint64
            )
        )


def test_empty_hashes():

    with pytest.raises(ValueError):

        signature_from_hashes(
            np.array(
                [],
                dtype=np.uint64
            )
        )