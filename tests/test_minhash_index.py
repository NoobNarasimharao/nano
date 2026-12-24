import pytest

from data.detect_minhash import (
    exact_shingles,
    exact_jaccard,
    prepare_bands,
    open_database,
    initialize_run,
    committed_documents,
    retrieve_candidates,
    write_batch
)


TEXT = (
    "Python is a programming language used "
    "for software development data analysis "
    "machine learning scientific computing "
    "automation education and building useful "
    "applications for people around the world."
)


def make_document(doc_id, split="train"):

    return {
        "id": doc_id,
        "text": TEXT,
        "filename": f"test_{split}.jsonl",
        "byte_offset": 0,
        "split": split
    }


def read_shingles(filename, offset, doc_id):

    return exact_shingles(TEXT)


def test_exact_jaccard():

    assert exact_jaccard(
        {1, 2, 3},
        {2, 3, 4}
    ) == 0.5


def test_empty_jaccard():

    assert exact_jaccard(
        set(),
        set()
    ) == 0.0


def test_identical_documents():

    shingles = exact_shingles(TEXT)

    assert exact_jaccard(
        shingles,
        shingles
    ) == 1.0


def test_band_count():

    keys = prepare_bands(TEXT, 16)

    assert len(keys) == 16

    assert len(set(keys)) == 16


def test_short_document():

    assert prepare_bands(
        "Hello Nano",
        16
    ) == []


def test_deterministic_bands():

    assert (
        prepare_bands(TEXT, 16)
        == prepare_bands(TEXT, 16)
    )


def test_sqlite_creation(tmp_path):

    db = open_database(
        tmp_path / "index.sqlite"
    )

    assert committed_documents(db) == 0

    db.close()


def test_candidate_retrieval(tmp_path):

    db = open_database(
        tmp_path / "index.sqlite"
    )

    keys = prepare_bands(TEXT, 16)

    write_batch(
        db,
        [make_document("doc1")],
        [keys],
        read_shingles,
        0
    )

    candidates = retrieve_candidates(
        db,
        keys
    )

    assert len(candidates) == 1

    assert candidates[0][1] == "doc1"

    db.close()


def test_cross_split_duplicate(tmp_path):

    db = open_database(
        tmp_path / "index.sqlite"
    )

    keys = prepare_bands(TEXT, 16)

    matches = write_batch(
        db,
        [
            make_document("validation1", "val"),
            make_document("training1", "train")
        ],
        [keys, keys],
        read_shingles,
        0
    )

    assert matches == 1

    similarity = db.execute(
        "SELECT jaccard FROM matches"
    ).fetchone()[0]

    assert similarity == 1.0

    assert committed_documents(db) == 2

    db.close()


def test_resume_settings(tmp_path):

    path = tmp_path / "index.sqlite"

    db = open_database(path)

    settings = {
        "bands": 16,
        "seed": 42
    }

    initialize_run(
        db,
        settings,
        resume=False
    )

    db.close()

    db = open_database(path)

    initialize_run(
        db,
        settings,
        resume=True
    )

    db.close()


def test_invalid_resume_settings(tmp_path):

    db = open_database(
        tmp_path / "index.sqlite"
    )

    initialize_run(
        db,
        {"bands": 16},
        resume=False
    )

    with pytest.raises(RuntimeError):

        initialize_run(
            db,
            {"bands": 32},
            resume=True
        )

    db.close()


def test_transaction_rollback(tmp_path):

    db = open_database(
        tmp_path / "index.sqlite"
    )

    keys = prepare_bands(TEXT, 16)

    def failing_reader(*args):

        raise RuntimeError(
            "Simulated reader failure"
        )

    with pytest.raises(RuntimeError):

        write_batch(
            db,
            [
                make_document("doc1"),
                make_document("doc2")
            ],
            [keys, keys],
            failing_reader,
            0
        )

    assert committed_documents(db) == 0

    band_count = db.execute(
        "SELECT COUNT(*) FROM bands"
    ).fetchone()[0]

    assert band_count == 0

    db.close()


def test_ineligible_document(tmp_path):

    db = open_database(
        tmp_path / "index.sqlite"
    )

    document = make_document("short1")

    document["text"] = "Hello Nano"

    write_batch(
        db,
        [document],
        [[]],
        read_shingles,
        0
    )

    eligible = db.execute(
        "SELECT eligible FROM documents"
    ).fetchone()[0]

    assert eligible == 0

    assert committed_documents(db) == 1

    db.close()