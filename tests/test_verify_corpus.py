import hashlib
import json

import pytest

from data.verify_corpus import (
    sha256_file,
    expected_split,
    expected_mixture,
    validate_record,
    verify_file,
    create_database,
    scan_file,
)


def make_record(split="train"):

    text = "Nano is a multilingual language model."

    return {
        "id": hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest(),

        "original_id": "original-document",
        "text": text,
        "source": "test_source",
        "repository": "test/repository",
        "language": "en",
        "category": "general",
        "license": "MIT",
        "mixture": "english",
        "split": split,
        "quality_version": "1.0",
    }


def write_records(path, records):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(record) + "\n"
            )


def test_sha256(tmp_path):

    path = tmp_path / "test.txt"

    path.write_bytes(b"Nano")

    assert sha256_file(path) == (
        hashlib.sha256(b"Nano").hexdigest()
    )


def test_train_split():

    assert expected_split(
        "english_train.jsonl"
    ) == "train"


def test_validation_split():

    assert expected_split(
        "english_val.jsonl"
    ) == "val"


def test_invalid_split():

    with pytest.raises(ValueError):

        expected_split("unknown.jsonl")


def test_mixture():

    assert expected_mixture(
        "native_telugu_train.jsonl"
    ) == "native_telugu"


def test_valid_record():

    assert validate_record(
        make_record(),
        "train",
        "english"
    )


def test_missing_field():

    record = make_record()

    del record["text"]

    with pytest.raises(ValueError):

        validate_record(
            record,
            "train",
            "english"
        )


def test_empty_text():

    record = make_record()

    record["text"] = ""

    with pytest.raises(ValueError):

        validate_record(
            record,
            "train",
            "english"
        )


def test_invalid_id():

    record = make_record()

    record["id"] = "invalid"

    with pytest.raises(ValueError):

        validate_record(
            record,
            "train",
            "english"
        )


def test_wrong_split():

    with pytest.raises(ValueError):

        validate_record(
            make_record(),
            "val",
            "english"
        )


def test_wrong_mixture():

    with pytest.raises(ValueError):

        validate_record(
            make_record(),
            "train",
            "mathematics"
        )


def test_file_integrity(tmp_path):

    path = tmp_path / "test.jsonl"

    path.write_bytes(b"Nano")

    metadata = {
        "file_bytes": 4,
        "sha256": sha256_file(path),
    }

    assert verify_file(
        path,
        metadata
    ) == metadata["sha256"]


def test_modified_file(tmp_path):

    path = tmp_path / "test.jsonl"

    path.write_bytes(b"Nano")

    metadata = {
        "file_bytes": 4,
        "sha256": sha256_file(path),
    }

    path.write_bytes(b"Test")

    with pytest.raises(ValueError):

        verify_file(
            path,
            metadata
        )


def test_streaming_scan(tmp_path):

    path = tmp_path / "english_train.jsonl"

    write_records(
        path,
        [make_record()]
    )

    database = create_database(
        tmp_path / "index.sqlite"
    )

    try:

        stats = scan_file(
            path,
            database
        )

        assert stats["documents"] == 1

        assert (
            stats["same_split_duplicates"] == 0
        )

    finally:

        database.close()


def test_same_split_duplicates(tmp_path):

    path = tmp_path / "english_train.jsonl"

    record = make_record()

    write_records(
        path,
        [record, record]
    )

    database = create_database(
        tmp_path / "index.sqlite"
    )

    try:

        stats = scan_file(
            path,
            database
        )

        assert (
            stats["same_split_duplicates"] == 1
        )

    finally:

        database.close()


def test_cross_split_duplicates(tmp_path):

    train = tmp_path / "english_train.jsonl"
    val = tmp_path / "english_val.jsonl"

    write_records(
        train,
        [make_record("train")]
    )

    write_records(
        val,
        [make_record("val")]
    )

    database = create_database(
        tmp_path / "index.sqlite"
    )

    try:

        scan_file(
            val,
            database
        )

        stats = scan_file(
            train,
            database
        )

        assert (
            stats["cross_split_duplicates"] == 1
        )

    finally:

        database.close()