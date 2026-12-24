import random

import pytest

from data.duplicate_index import (
    DuplicateIndex,
    split_bands
)

from data.simhash import hamming_distance


@pytest.fixture
def index(tmp_path):

    database = DuplicateIndex(
        tmp_path / "test.sqlite"
    )

    yield database

    database.close()


def insert(index, document_id, fingerprint, split="train"):

    return index.insert(
        document_id=document_id,
        fingerprint=fingerprint,
        split=split,
        mixture="english",
        filename="test.jsonl",
        byte_offset=0,
        word_count=100
    )


def test_zero_bands():

    assert split_bands(0) == (
        0, 0, 0, 0
    )


def test_maximum_bands():

    assert split_bands(
        (1 << 64) - 1
    ) == (
        65535,
        65535,
        65535,
        65535
    )


def test_known_bands():

    assert split_bands(
        0x123456789ABCDEF0
    ) == (
        0xDEF0,
        0x9ABC,
        0x5678,
        0x1234
    )


def test_invalid_fingerprint():

    with pytest.raises(ValueError):
        split_bands(-1)


def test_band_guarantee():

    rng = random.Random(42)

    for _ in range(1000):

        original = rng.getrandbits(64)

        modified = original

        for bit in rng.sample(
            range(64),
            rng.randint(0, 3)
        ):

            modified ^= 1 << bit

        assert hamming_distance(
            original,
            modified
        ) <= 3

        assert any(
            a == b
            for a, b in zip(
                split_bands(original),
                split_bands(modified)
            )
        )


def test_insert(index):

    insert(index, "doc1", 12345)

    assert index.document_count() == 1


def test_identical_candidate(index):

    insert(index, "doc1", 12345)

    candidates = list(
        index.candidates(12345)
    )

    assert len(candidates) == 1

    assert candidates[0]["document_id"] == "doc1"

    assert candidates[0]["hamming_distance"] == 0


def test_three_bit_candidate(index):

    fingerprint = 0x123456789ABCDEF0

    insert(index, "doc1", fingerprint)

    modified = (
        fingerprint
        ^ (1 << 0)
        ^ (1 << 16)
        ^ (1 << 32)
    )

    candidates = list(
        index.candidates(modified)
    )

    assert len(candidates) == 1

    assert candidates[0]["hamming_distance"] == 3


def test_hamming_rejection(index):

    insert(index, "doc1", 0)

    assert list(
        index.candidates(15)
    ) == []


def test_candidate_not_repeated(index):

    insert(index, "doc1", 123)

    candidates = list(
        index.candidates(123)
    )

    assert len(candidates) == 1


def test_cross_split_candidate(index):

    insert(
        index,
        "validation_doc",
        123,
        split="val"
    )

    candidates = list(
        index.candidates(123)
    )

    assert candidates[0]["split"] == "val"


def test_invalid_threshold(index):

    with pytest.raises(ValueError):

        list(
            index.candidates(
                123,
                maximum_distance=4
            )
        )


def test_match_storage(index):

    index.add_match(
        "doc1",
        "doc2",
        "train",
        "val",
        2,
        0.95
    )

    assert index.match_count() == 1


def test_match_deduplication(index):

    index.add_match(
        "doc1",
        "doc2",
        "train",
        "val",
        2,
        0.95
    )

    index.add_match(
        "doc2",
        "doc1",
        "val",
        "train",
        2,
        0.95
    )

    assert index.match_count() == 1


def test_index_against_brute_force(index):

    rng = random.Random(42)

    fingerprints = {}

    for i in range(100):

        fingerprint = rng.getrandbits(64)

        fingerprints[str(i)] = fingerprint

        insert(
            index,
            str(i),
            fingerprint
        )

    for fingerprint in fingerprints.values():

        query = fingerprint ^ 0b111

        expected = {
            document_id
            for document_id, value
            in fingerprints.items()
            if hamming_distance(query, value) <= 3
        }

        actual = {
            candidate["document_id"]
            for candidate
            in index.candidates(query)
        }

        assert actual == expected