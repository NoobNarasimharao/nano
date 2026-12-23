import argparse
import hashlib
import json
import sqlite3

from collections import Counter
from pathlib import Path

from tqdm import tqdm

from data.quality_filter import (
    clean_document,
    fingerprint
)


PROCESSED = Path("datasets/processed")

CONVERSATIONS = Path(
    "datasets/tinglish/conversations"
)

SYNTHETIC = Path(
    "datasets/tinglish/synthetic"
)

OUTPUT = Path(
    "datasets/audited"
)

REPORT = Path(
    "datasets/reports/corpus_audit.json"
)


SOURCE_CONFIG = [

    (
        "english",
        "english",
        "general"
    ),

    (
        "telugu",
        "native_telugu",
        "general"
    ),

    (
        "telugu_indiccorp",
        "native_telugu",
        "general"
    ),

    (
        "programming",
        "programming",
        "programming"
    ),

    (
        "mathematics",
        "mathematics",
        "mathematics"
    )
]


def get_sources():

    sources = []

    # Validation first.
    # Exact matches found later in training
    # will be rejected.

    for split in ("val", "train"):

        for name, mixture, category in SOURCE_CONFIG:

            sources.append({
                "path": PROCESSED / (
                    f"{name}_{split}.jsonl"
                ),
                "name": name,
                "mixture": mixture,
                "category": category,
                "split": split,
                "derived": False
            })

    sources.extend([

        {
            "path": SYNTHETIC / "tinglish_train.jsonl",
            "name": "synthetic_tinglish",
            "mixture": "tinglish",
            "category": "general",
            "split": "train",
            "derived": True
        },

        {
            "path": CONVERSATIONS / "indictalk_romanized.jsonl",
            "name": "indictalk_romanized",
            "mixture": "tinglish",
            "category": "conversation",
            "split": "train",
            "derived": False
        },

        {
            "path": CONVERSATIONS / "indictalk_native_mixed.jsonl",
            "name": "indictalk_native_mixed",
            "mixture": "native_mixed",
            "category": "conversation",
            "split": "train",
            "derived": False
        }
    ])

    return sources


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            chunk = file.read(
                1024 * 1024
            )

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def create_database():

    database = sqlite3.connect(
        OUTPUT / "audit.sqlite",
        timeout=120
    )

    database.execute(
        "PRAGMA journal_mode=WAL"
    )

    database.execute(
        "PRAGMA synchronous=NORMAL"
    )

    database.execute(
        """
        CREATE TABLE documents (
            fingerprint TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            split TEXT NOT NULL
        )
        """
    )

    database.execute(
        """
        CREATE TABLE parents (
            id TEXT PRIMARY KEY,
            split TEXT NOT NULL
        )
        """
    )

    database.commit()

    return database


def register_parents(database, sources):

    print("\nRegistering parent document IDs...")

    for source in sources:

        if source["name"] not in {
            "telugu",
            "telugu_indiccorp"
        }:
            continue

        with source["path"].open(
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                record = json.loads(line)

                parent_id = record.get("id")

                if not parent_id:
                    continue

                existing = database.execute(
                    """
                    SELECT split
                    FROM parents
                    WHERE id = ?
                    """,
                    (parent_id,)
                ).fetchone()

                if existing:

                    if existing[0] != source["split"]:

                        raise RuntimeError(
                            "Parent split leakage: "
                            + parent_id
                        )

                    continue

                database.execute(
                    """
                    INSERT INTO parents
                    VALUES (?, ?)
                    """,
                    (
                        parent_id,
                        source["split"]
                    )
                )

        database.commit()

    count = database.execute(
        "SELECT COUNT(*) FROM parents"
    ).fetchone()[0]

    print("Registered parent IDs:", count)


def audit_source(
    source,
    database,
    output_file,
    max_records=None
):

    stats = Counter()
    reasons = Counter()

    progress = tqdm(
        desc=(
            source["name"]
            + " / "
            + source["split"]
        ),
        unit="doc"
    )

    with source["path"].open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if (
                max_records is not None
                and stats["scanned"] >= max_records
            ):
                break

            stats["scanned"] += 1

            progress.update(1)

            try:

                record = json.loads(line)

            except json.JSONDecodeError:

                stats["rejected"] += 1
                reasons["invalid_json"] += 1

                continue

            if not isinstance(record, dict):

                stats["rejected"] += 1
                reasons["invalid_record"] += 1

                continue

            if source["derived"]:

                parent_id = record.get(
                    "parent_id"
                )

                parent = database.execute(
                    """
                    SELECT split
                    FROM parents
                    WHERE id = ?
                    """,
                    (parent_id,)
                ).fetchone()

                if parent is None:

                    stats["rejected"] += 1
                    reasons["unknown_parent"] += 1

                    continue

                if parent[0] != source["split"]:

                    stats["rejected"] += 1
                    reasons["parent_split_leakage"] += 1

                    continue

            cleaned, reason = clean_document(
                record.get("text"),
                category=source["category"]
            )

            if cleaned is None:

                stats["rejected"] += 1
                reasons[reason] += 1

                continue

            # Preserve code case and whitespace
            # when detecting exact duplicates.

            if source["category"] == "programming":

                digest = hashlib.sha256(
                    cleaned.encode("utf-8")
                ).hexdigest()

            else:

                digest = fingerprint(cleaned)

            existing = database.execute(
                """
                SELECT source, split
                FROM documents
                WHERE fingerprint = ?
                """,
                (digest,)
            ).fetchone()

            if existing:

                stats["duplicates"] += 1

                if existing[1] != source["split"]:

                    stats["cross_split_duplicates"] += 1

                else:

                    stats["same_split_duplicates"] += 1

                continue

            database.execute(
                """
                INSERT INTO documents
                VALUES (?, ?, ?)
                """,
                (
                    digest,
                    source["name"],
                    source["split"]
                )
            )

            # Keep source attribution and provenance.
            # Avoid storing conversation text twice.

            audited = {
                key: value
                for key, value in record.items()
                if key not in {
                    "text",
                    "conversation"
                }
            }

            audited.update({
                "id": digest,
                "original_id": record.get("id"),
                "text": cleaned,
                "source": source["name"],
                "category": source["category"],
                "mixture": source["mixture"],
                "split": source["split"],
                "quality_version": "1.0"
            })

            output_file.write(
                json.dumps(
                    audited,
                    ensure_ascii=False
                ) + "\n"
            )

            stats["accepted"] += 1

            stats["text_bytes"] += len(
                cleaned.encode("utf-8")
            )

            if stats["accepted"] % 1000 == 0:

                database.commit()

                output_file.flush()

                progress.set_postfix(
                    accepted=stats["accepted"],
                    rejected=stats["rejected"],
                    duplicates=stats["duplicates"]
                )

    database.commit()

    output_file.flush()

    progress.close()

    result = dict(stats)

    result["text_mib"] = round(
        stats["text_bytes"] / 1024**2,
        3
    )

    result["rejection_reasons"] = dict(
        reasons
    )

    return result


def build(max_records=None):

    sources = get_sources()

    for source in sources:

        if not source["path"].exists():

            raise FileNotFoundError(
                source["path"]
            )

    if OUTPUT.exists():

        raise FileExistsError(
            "datasets/audited already exists. "
            "Back it up before rebuilding."
        )

    OUTPUT.mkdir(
        parents=True
    )

    database = create_database()

    outputs = {}
    source_reports = {}
    totals = Counter()

    try:

        register_parents(
            database,
            sources
        )

        for source in sources:

            key = (
                source["mixture"],
                source["split"]
            )

            if key not in outputs:

                path = OUTPUT / (
                    f"{key[0]}_{key[1]}.jsonl"
                )

                outputs[key] = path.open(
                    "w",
                    encoding="utf-8",
                    newline="\n"
                )

            result = audit_source(
                source,
                database,
                outputs[key],
                max_records=max_records
            )

            report_key = (
                source["name"]
                + "_"
                + source["split"]
            )

            source_reports[
                report_key
            ] = result

            for field in (
                "scanned",
                "accepted",
                "rejected",
                "duplicates",
                "cross_split_duplicates",
                "same_split_duplicates",
                "text_bytes"
            ):

                totals[field] += result.get(
                    field,
                    0
                )

    finally:

        for file in outputs.values():
            file.close()

        database.close()

    manifest = {}

    print("\nCalculating SHA-256 fingerprints...")

    for path in sorted(
        OUTPUT.glob("*.jsonl")
    ):

        manifest[path.name] = {
            "file_bytes": path.stat().st_size,
            "file_mib": round(
                path.stat().st_size / 1024**2,
                3
            ),
            "sha256": sha256_file(path)
        }

    report = {
        "quality_version": "1.0",
        "test_mode": max_records is not None,
        "max_records_per_source": max_records,
        "totals": dict(totals),
        "total_text_mib": round(
            totals["text_bytes"] / 1024**2,
            3
        ),
        "acceptance_rate": round(
            totals["accepted"]
            / max(totals["scanned"], 1)
            * 100,
            3
        ),
        "sources": source_reports,
        "manifest": manifest,
        "limitations": [
            "Normalized exact deduplication only",
            "No semantic near-duplicate detection",
            "IndicTalk restricted to training",
            "Privacy filtering is heuristic",
            "No comprehensive content safety audit"
        ]
    }

    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("NANO CORPUS AUDIT COMPLETE")
    print("=" * 60)

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        )
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-records",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if (
        args.max_records is not None
        and args.max_records <= 0
    ):

        parser.error(
            "--max-records must be positive"
        )

    build(
        max_records=args.max_records
    )