import argparse
import hashlib
import json
import re
import sqlite3
import time

from pathlib import Path

import yaml
from tqdm import tqdm

from tokenizer.freeze import verify as verify_tokenizer


CONFIG_PATH = Path("configs/quality_audit.yaml")

SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")

REQUIRED_FIELDS = {
    "id",
    "original_id",
    "text",
    "source",
    "repository",
    "language",
    "category",
    "license",
    "mixture",
    "split",
    "quality_version",
}


def load_config(path=CONFIG_PATH):

    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def sha256_file(path, chunk_size=1024 * 1024):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        while True:

            chunk = file.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def expected_split(filename):

    if filename.endswith("_train.jsonl"):
        return "train"

    if filename.endswith("_val.jsonl"):
        return "val"

    raise ValueError(
        f"Unknown dataset split: {filename}"
    )


def expected_mixture(filename):

    split = expected_split(filename)

    return filename.removesuffix(
        f"_{split}.jsonl"
    )


def validate_record(record, split, mixture):

    if not isinstance(record, dict):
        raise ValueError("Record is not an object.")

    missing = REQUIRED_FIELDS - record.keys()

    if missing:
        raise ValueError(
            f"Missing fields: {sorted(missing)}"
        )

    if not isinstance(record["id"], str):
        raise ValueError("Invalid document ID type.")

    if not SHA256_PATTERN.fullmatch(record["id"]):
        raise ValueError("Invalid document ID.")

    text = record["text"]

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty or invalid text.")

    if "\ufffd" in text:
        raise ValueError("Invalid Unicode character.")

    if record["split"] != split:
        raise ValueError("Incorrect dataset split.")

    if record["mixture"] != mixture:
        raise ValueError("Incorrect dataset mixture.")

    if record["quality_version"] != "1.0":
        raise ValueError("Unexpected quality version.")

    for field in (
        "source",
        "repository",
        "language",
        "category",
        "original_id",
    ):

        value = record[field]

        if not isinstance(value, str) or not value.strip():

            raise ValueError(
                f"Invalid provenance field: {field}"
            )

    return True


def verify_file(path, metadata):

    actual_size = path.stat().st_size

    if actual_size != metadata["file_bytes"]:

        raise ValueError(
            f"File size mismatch: {path.name}"
        )

    actual_hash = sha256_file(path)

    if actual_hash != metadata["sha256"]:

        raise ValueError(
            f"SHA256 mismatch: {path.name}"
        )

    return actual_hash


def create_database(path, cache_mib=32):

    database = sqlite3.connect(path)

    database.execute(
        "PRAGMA journal_mode=WAL"
    )

    database.execute(
        "PRAGMA synchronous=NORMAL"
    )

    database.execute(
        f"PRAGMA cache_size=-{cache_mib * 1024}"
    )

    database.execute(
        "PRAGMA temp_store=FILE"
    )

    database.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            split TEXT NOT NULL,
            mixture TEXT NOT NULL,
            source TEXT NOT NULL
        )
    """)

    database.commit()

    return database


def scan_file(
    path,
    database,
    commit_interval=1000
):

    split = expected_split(path.name)
    mixture = expected_mixture(path.name)

    stats = {
        "documents": 0,
        "text_bytes": 0,
        "same_split_duplicates": 0,
        "cross_split_duplicates": 0,
        "missing_license": 0,
    }

    with open(path, "rb") as file:

        progress = tqdm(
            total=path.stat().st_size,
            unit="B",
            unit_scale=True,
            desc=path.name
        )

        try:

            for line_number, line in enumerate(
                file,
                start=1
            ):

                progress.update(len(line))

                try:

                    record = json.loads(
                        line.decode("utf-8")
                    )

                    validate_record(
                        record,
                        split,
                        mixture
                    )

                except (
                    ValueError,
                    TypeError,
                    UnicodeError
                ) as error:

                    raise ValueError(
                        f"{path.name}:{line_number}: "
                        f"{type(error).__name__}"
                    ) from None

                stats["documents"] += 1

                stats["text_bytes"] += len(
                    record["text"].encode("utf-8")
                )

                license_value = record["license"]

                if (
                    not isinstance(license_value, str)
                    or license_value.strip().lower()
                    in {"", "unknown", "none", "null"}
                ):

                    stats["missing_license"] += 1

                cursor = database.execute(
                    """
                    INSERT OR IGNORE INTO documents
                    (id, split, mixture, source)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        record["id"],
                        split,
                        mixture,
                        record["source"]
                    )
                )

                if cursor.rowcount == 0:

                    existing = database.execute(
                        """
                        SELECT split
                        FROM documents
                        WHERE id = ?
                        """,
                        (record["id"],)
                    ).fetchone()

                    if existing[0] == split:

                        stats[
                            "same_split_duplicates"
                        ] += 1

                    else:

                        stats[
                            "cross_split_duplicates"
                        ] += 1

                if (
                    stats["documents"]
                    % commit_interval == 0
                ):

                    database.commit()

        finally:

            progress.close()

    database.commit()

    return stats


def run():

    start = time.perf_counter()

    config = load_config()

    paths = config["paths"]
    processing = config["processing"]

    input_dir = Path(paths["input_dir"])
    input_report = Path(paths["input_report"])

    reports_dir = Path(paths["reports_dir"])
    index_dir = Path(paths["index_dir"])

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    index_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        reports_dir / "corpus_integrity.json"
    )

    database_path = (
        index_dir / "integrity.sqlite"
    )

    if report_path.exists():

        raise FileExistsError(
            f"Existing report: {report_path}"
        )

    if database_path.exists():

        raise FileExistsError(
            f"Existing index: {database_path}"
        )

    print("Verifying frozen tokenizer...")

    tokenizer_manifest = verify_tokenizer()

    with open(
        input_report,
        encoding="utf-8"
    ) as file:

        previous = json.load(file)

    if previous["test_mode"]:

        raise RuntimeError(
            "Cannot use a smoke-test corpus."
        )

    manifest = previous["manifest"]

    expected_files = set(manifest)

    actual_files = {
        path.name
        for path in input_dir.glob("*.jsonl")
    }

    if expected_files != actual_files:

        raise RuntimeError(
            "Corpus file list differs from manifest."
        )

    filenames = sorted(
        expected_files,
        key=lambda name: (
            expected_split(name) != "val",
            name
        )
    )

    print("\nVerifying corpus file hashes...")

    for filename in filenames:

        verify_file(
            input_dir / filename,
            manifest[filename]
        )

        print("Verified:", filename)

    database = create_database(
        database_path,
        processing["sqlite_cache_mib"]
    )

    results = {}

    totals = {
        "documents": 0,
        "text_bytes": 0,
        "same_split_duplicates": 0,
        "cross_split_duplicates": 0,
        "missing_license": 0,
    }

    try:

        for filename in filenames:

            path = input_dir / filename

            stats = scan_file(
                path,
                database,
                processing["commit_interval"]
            )

            results[filename] = stats

            for key in totals:

                totals[key] += stats[key]

            print(
                f"{filename}: "
                f"{stats['documents']:,} documents"
            )

        unique_documents = database.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]

        database.execute(
            "PRAGMA wal_checkpoint(TRUNCATE)"
        )

    finally:

        database.close()

    print("\nRechecking corpus file hashes...")

    for filename in filenames:

        verify_file(
            input_dir / filename,
            manifest[filename]
        )

    checks = {
        "tokenizer_verified": True,
        "file_hashes_verified": True,
        "file_sizes_verified": True,
        "file_list_verified": True,
        "record_schema_verified": True,

        "document_count_matches": (
            totals["documents"]
            == previous["totals"]["accepted"]
        ),

        "text_bytes_match": (
            totals["text_bytes"]
            == previous["totals"]["text_bytes"]
        ),

        "no_same_split_duplicate_ids": (
            totals["same_split_duplicates"] == 0
        ),

        "no_cross_split_duplicate_ids": (
            totals["cross_split_duplicates"] == 0
        ),

        "unique_document_count_matches": (
            unique_documents == totals["documents"]
        ),
    }

    report = {
        "project": "Nano",
        "phase": "5.2.1",
        "version": "1.0",
        "tokenizer_sha256": (
            tokenizer_manifest["sha256"]
        ),
        "input_report_sha256": (
            sha256_file(input_report)
        ),
        "files": results,
        "totals": totals,
        "unique_documents": unique_documents,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "elapsed_seconds": round(
            time.perf_counter() - start,
            2
        ),
        "limitations": [
            "Duplicate checks compare stored document IDs.",
            "No semantic near-duplicate detection yet.",
            "License metadata is not independently verified.",
            "No comprehensive privacy or safety review yet.",
            "No instruction dataset audit yet."
        ],
    }

    temporary = report_path.with_suffix(
        ".json.tmp"
    )

    with open(
        temporary,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

        file.write("\n")

    temporary.replace(report_path)

    print("\n" + "=" * 60)
    print("NANO CORPUS INTEGRITY REPORT")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        )
    )

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    print("\nReport:", report_path)

    if not report["all_checks_passed"]:

        raise RuntimeError(
            "Corpus integrity verification failed."
        )

    print("\nCORPUS INTEGRITY VERIFIED")


def main():

    parser = argparse.ArgumentParser(
        description="Verify Nano audited corpus"
    )

    parser.parse_args()

    run()


if __name__ == "__main__":

    main()