import json

import pytest

from data.resolve_privacy import (
    load_flags,
    materialize_privacy_file
)

from data.audit_privacy import (
    sha256_file
)


def make_entry(
    document_id="doc1",
    filename="english_train.jsonl",
    split="train",
    flags=None
):

    if flags is None:

        flags = ["email"]

    return {
        "document_id": document_id,
        "filename": filename,
        "split": split,
        "severity": "review",
        "flags": flags
    }


def write_records(path, records):

    with path.open(
        "w",
        encoding="utf-8"
    ) as f:

        for record in records:

            f.write(
                json.dumps(record)
                + "\n"
            )


def make_report(path):

    return {
        "flags_sha256": sha256_file(path),

        "totals": {
            "flagged_documents": 1,
            "high_priority_documents": 0,
            "review_documents": 1
        },

        "flag_counts": {
            "email": 1
        },

        "files": {
            "english_train.jsonl": {
                "flagged_documents": 1
            }
        }
    }


def test_load_flags(tmp_path):

    path = tmp_path / "flags.jsonl"

    write_records(
        path,
        [make_entry()]
    )

    report = make_report(path)

    result = load_flags(
        path,
        report
    )

    assert len(result) == 1

    assert "doc1" in result


def test_invalid_flags_hash(tmp_path):

    path = tmp_path / "flags.jsonl"

    write_records(
        path,
        [make_entry()]
    )

    report = make_report(path)

    report["flags_sha256"] = "invalid"

    with pytest.raises(RuntimeError):

        load_flags(path, report)


def test_duplicate_flag_id(tmp_path):

    path = tmp_path / "flags.jsonl"

    write_records(
        path,
        [
            make_entry(),
            make_entry()
        ]
    )

    report = make_report(path)

    with pytest.raises(RuntimeError):

        load_flags(path, report)


def test_severity_mismatch(tmp_path):

    path = tmp_path / "flags.jsonl"

    entry = make_entry()

    entry["severity"] = "high_priority"

    write_records(
        path,
        [entry]
    )

    report = make_report(path)

    with pytest.raises(RuntimeError):

        load_flags(path, report)


def test_training_quarantine(tmp_path):

    source = (
        tmp_path / "english_train.jsonl"
    )

    destination = (
        tmp_path / "output.jsonl"
    )

    write_records(
        source,
        [
            {"id": "doc1", "text": "First"},
            {"id": "doc2", "text": "Second"}
        ]
    )

    result, removed = (
        materialize_privacy_file(
            source,
            destination,
            {
                "doc1": make_entry()
            }
        )
    )

    assert removed == {"doc1"}

    assert result["retained_documents"] == 1

    assert result["excluded_documents"] == 1

    saved = json.loads(
        destination.read_text()
    )

    assert saved["id"] == "doc2"


def test_validation_quarantine(tmp_path):

    source = (
        tmp_path / "english_val.jsonl"
    )

    destination = (
        tmp_path / "output.jsonl"
    )

    write_records(
        source,
        [
            {"id": "doc1", "text": "First"},
            {"id": "doc2", "text": "Second"}
        ]
    )

    result, removed = (
        materialize_privacy_file(
            source,
            destination,
            {
                "doc1": make_entry(
                    filename="english_val.jsonl",
                    split="val"
                )
            }
        )
    )

    assert removed == {"doc1"}

    assert result["retained_documents"] == 1


def test_original_preserved(tmp_path):

    source = (
        tmp_path / "english_train.jsonl"
    )

    output = (
        tmp_path / "output.jsonl"
    )

    write_records(
        source,
        [
            {"id": "doc1", "text": "Example"}
        ]
    )

    original = source.read_bytes()

    materialize_privacy_file(
        source,
        output,
        {"doc1": make_entry()}
    )

    assert source.read_bytes() == original


def test_unflagged_bytes_preserved(tmp_path):

    source = (
        tmp_path / "english_train.jsonl"
    )

    output = (
        tmp_path / "output.jsonl"
    )

    source.write_bytes(
        b'{"id":"doc1","text":"Example"}\r\n'
    )

    materialize_privacy_file(
        source,
        output,
        {}
    )

    assert (
        source.read_bytes()
        == output.read_bytes()
    )


def test_wrong_file_reference(tmp_path):

    source = (
        tmp_path / "english_train.jsonl"
    )

    output = (
        tmp_path / "output.jsonl"
    )

    write_records(
        source,
        [
            {"id": "doc1", "text": "Example"}
        ]
    )

    flagged = {
        "doc1": make_entry(
            filename="programming_train.jsonl"
        )
    }

    with pytest.raises(RuntimeError):

        materialize_privacy_file(
            source,
            output,
            flagged
        )


def test_text_byte_reconciliation(tmp_path):

    source = (
        tmp_path / "english_train.jsonl"
    )

    output = (
        tmp_path / "output.jsonl"
    )

    write_records(
        source,
        [
            {"id": "doc1", "text": "Hello"},
            {"id": "doc2", "text": "నమస్కారం"}
        ]
    )

    result, _ = materialize_privacy_file(
        source,
        output,
        {"doc1": make_entry()}
    )

    assert result["excluded_text_bytes"] == 5

    assert (
        result["retained_text_bytes"]
        == len("నమస్కారం".encode("utf-8"))
    )