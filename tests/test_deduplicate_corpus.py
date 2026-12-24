import json

import pytest

from data.deduplicate_corpus import (
    exact_fingerprint,
    plan_exclusions,
    materialize_file
)


def document(seq, split="train"):

    return {
        "id": f"doc_{seq}",
        "split": split,
        "filename": f"english_{split}.jsonl"
    }


def removed_ids(manifest):

    return {
        entry["document_id"]
        for entry in manifest
    }


def test_exact_fingerprint():

    assert (
        exact_fingerprint("Hello Nano")
        == exact_fingerprint("Hello Nano")
    )


def test_preserve_case():

    assert (
        exact_fingerprint("Nano")
        != exact_fingerprint("nano")
    )


def test_preserve_code_indentation():

    assert (
        exact_fingerprint("    return x")
        != exact_fingerprint("return x")
    )


def test_line_endings():

    assert (
        exact_fingerprint("Hello\r\nNano")
        == exact_fingerprint("Hello\nNano")
    )


def test_cross_split_review_quarantine():

    nodes = {
        1: document(1, "val"),
        2: document(2, "train")
    }

    result = plan_exclusions(
        nodes,
        [(1, 2, 0.72)],
        []
    )

    assert removed_ids(result) == {
        "doc_2"
    }


def test_preserve_validation_pair():

    nodes = {
        1: document(1, "val"),
        2: document(2, "val")
    }

    result = plan_exclusions(
        nodes,
        [(1, 2, 0.99)],
        [[1, 2]]
    )

    assert result == []


def test_exact_training_duplicate():

    nodes = {
        1: document(1),
        2: document(2)
    }

    result = plan_exclusions(
        nodes,
        [],
        [[1, 2]]
    )

    assert removed_ids(result) == {
        "doc_2"
    }


def test_exact_validation_overlap():

    nodes = {
        1: document(1, "train"),
        2: document(2, "val")
    }

    result = plan_exclusions(
        nodes,
        [],
        [[1, 2]]
    )

    assert removed_ids(result) == {
        "doc_1"
    }


def test_exact_copy_propagation():

    nodes = {
        1: document(1, "val"),
        2: document(2),
        3: document(3)
    }

    result = plan_exclusions(
        nodes,
        [(1, 2, 0.78)],
        [[2, 3]]
    )

    assert removed_ids(result) == {
        "doc_2",
        "doc_3"
    }


def test_nontransitive_near_duplicates():

    nodes = {
        1: document(1),
        2: document(2),
        3: document(3)
    }

    result = plan_exclusions(
        nodes,
        [
            (1, 2, 0.91),
            (2, 3, 0.89)
        ],
        []
    )

    assert removed_ids(result) == {
        "doc_2"
    }


def test_removed_representative_not_reused():

    nodes = {
        1: document(1, "val"),
        2: document(2),
        3: document(3)
    }

    result = plan_exclusions(
        nodes,
        [
            (1, 2, 0.73),
            (2, 3, 0.92)
        ],
        []
    )

    assert removed_ids(result) == {
        "doc_2"
    }


def test_training_review_preserved():

    nodes = {
        1: document(1),
        2: document(2)
    }

    result = plan_exclusions(
        nodes,
        [(1, 2, 0.80)],
        []
    )

    assert result == []


def test_materialization(tmp_path):

    source = tmp_path / "english_train.jsonl"

    destination = tmp_path / "output.jsonl"

    records = [
        {"id": "a", "text": "First"},
        {"id": "b", "text": "Second"}
    ]

    source.write_text(
        "\n".join(
            json.dumps(record)
            for record in records
        ) + "\n",
        encoding="utf-8"
    )

    original = source.read_bytes()

    stats, removed = materialize_file(
        source,
        destination,
        {"b"}
    )

    assert removed == {"b"}

    assert stats["retained_documents"] == 1

    assert stats["excluded_documents"] == 1

    assert source.read_bytes() == original

    result = json.loads(
        destination.read_text()
    )

    assert result["id"] == "a"


def test_validation_materialization(tmp_path):

    source = tmp_path / "english_val.jsonl"

    destination = tmp_path / "output.jsonl"

    source.write_bytes(
        b'{"id":"a","text":"validation"}\r\n'
    )

    materialize_file(
        source,
        destination,
        set()
    )

    assert (
        source.read_bytes()
        == destination.read_bytes()
    )


def test_validation_removal_rejected(tmp_path):

    source = tmp_path / "english_val.jsonl"

    destination = tmp_path / "output.jsonl"

    source.write_text(
        '{"id":"a","text":"validation"}\n'
    )

    with pytest.raises(RuntimeError):

        materialize_file(
            source,
            destination,
            {"a"}
        )