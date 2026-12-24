import argparse
import hashlib
import json
import multiprocessing as mp
import time

from collections import Counter
from functools import partial
from itertools import islice
from pathlib import Path

import yaml

from tqdm import tqdm

from data.simhash import (
    simhash,
    extract_words,
    build_shingles,
    jaccard_similarity
)

from data.duplicate_index import DuplicateIndex

from tokenizer.freeze import verify as verify_tokenizer


CONFIG_PATH = Path(
    "configs/quality_audit.yaml"
)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while chunk := file.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def stream_documents(files, limit=None):

    for path in files:

        count = 0

        with path.open("rb") as file:

            while True:

                if limit is not None and count >= limit:
                    break

                offset = file.tell()

                line = file.readline()

                if not line:
                    break

                record = json.loads(line)

                yield {
                    "document_id": record["id"],
                    "text": record["text"],
                    "split": record["split"],
                    "mixture": record["mixture"],
                    "category": record["category"],
                    "filename": path.name,
                    "byte_offset": offset
                }

                count += 1


def fingerprint_document(
    record,
    shingle_size,
    minimum_words
):

    result = simhash(
        record["text"],
        shingle_size=shingle_size,
        minimum_words=minimum_words
    )

    record["fingerprint"] = result.fingerprint
    record["eligible"] = result.eligible
    record["word_count"] = result.word_count

    return record


def batches(iterator, batch_size):

    iterator = iter(iterator)

    while True:

        batch = list(
            islice(iterator, batch_size)
        )

        if not batch:
            break

        yield batch


class CorpusReader:

    def __init__(self, input_dir):

        self.input_dir = Path(input_dir)
        self.handles = {}

    def read(self, filename, offset, expected_id):

        if filename not in self.handles:

            self.handles[filename] = (
                self.input_dir / filename
            ).open("rb")

        file = self.handles[filename]

        file.seek(offset)

        record = json.loads(
            file.readline()
        )

        if record["id"] != expected_id:
            raise RuntimeError(
                "Corpus offset integrity failure"
            )

        return record["text"]

    def close(self):

        for file in self.handles.values():
            file.close()

        self.handles.clear()


def verify_inputs(input_dir, files, report_dir):

    verify_tokenizer()

    audit_path = (
        report_dir / "corpus_audit.json"
    )

    integrity_path = (
        report_dir / "corpus_integrity.json"
    )

    audit = json.loads(
        audit_path.read_text(encoding="utf-8")
    )

    integrity = json.loads(
        integrity_path.read_text(encoding="utf-8")
    )

    if not integrity["all_checks_passed"]:
        raise RuntimeError(
            "Corpus integrity verification failed"
        )

    if (
        integrity["input_report_sha256"]
        != sha256_file(audit_path)
    ):
        raise RuntimeError(
            "Corpus audit report changed"
        )

    # Locate the original audit file manifest.
    # Match by filename and SHA256, not hash alone.

    manifest = {}

    def visit(value, key=None):

        if isinstance(value, dict):

            if "sha256" in value:

                filename = (
                    value.get("filename")
                    or value.get("file")
                    or value.get("path")
                    or key
                )

                if isinstance(filename, str):

                    name = Path(filename).name

                    if name.endswith(".jsonl"):
                        manifest[name] = value["sha256"]

            for child_key, child in value.items():
                visit(child, child_key)

        elif isinstance(value, list):

            for child in value:
                visit(child)

    visit(audit)

    expected_names = set(
        integrity["files"]
    )

    actual_names = {
        path.name for path in files
    }

    if actual_names != expected_names:
        raise RuntimeError(
            "Corpus file list mismatch"
        )

    hashes = {}

    for path in files:

        actual = sha256_file(path)

        expected = manifest.get(path.name)

        if expected is None:
            raise RuntimeError(
                f"Missing manifest entry: {path.name}"
            )

        if actual != expected:
            raise RuntimeError(
                f"Hash mismatch: {path.name}"
            )

        hashes[path.name] = actual

        print("Verified:", path.name)

    return integrity, hashes


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workers",
        type=int,
        default=1
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum documents per corpus file"
    )

    parser.add_argument(
        "--run-name",
        required=True
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("Workers must be positive")

    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")

    if not args.run_name.replace(
        "-", ""
    ).replace("_", "").isalnum():
        parser.error("Invalid run name")

    config = yaml.safe_load(
        CONFIG_PATH.read_text(
            encoding="utf-8"
        )
    )

    settings = config["near_duplicate"]
    processing = config["processing"]

    if settings["hash_bits"] != 64:
        raise ValueError("Expected 64-bit SimHash")

    if not settings["enabled"]:
        raise RuntimeError(
            "Near-duplicate detection is disabled"
        )

    if not settings["validation_first"]:
        raise RuntimeError(
            "Validation-first processing is required"
        )

    input_dir = Path(
        config["paths"]["input_dir"]
    )

    report_dir = Path(
        config["paths"]["reports_dir"]
    )

    run_dir = (
        Path(config["paths"]["index_dir"])
        / args.run_name
    )

    report_path = (
        report_dir
        / f"near_duplicates_{args.run_name}.json"
    )

    if run_dir.exists() or report_path.exists():
        raise FileExistsError(
            "Run already exists. Use a new run name."
        )

    files = sorted(
        input_dir.glob("*.jsonl"),
        key=lambda path: (
            not path.name.endswith("_val.jsonl"),
            path.name
        )
    )

    if not files:
        raise RuntimeError("No corpus files found")

    integrity, initial_hashes = verify_inputs(
        input_dir,
        files,
        report_dir
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    index = DuplicateIndex(
        run_dir / "duplicates.sqlite",
        cache_mib=processing["sqlite_cache_mib"]
    )

    reader = CorpusReader(input_dir)

    shingle_size = settings["shingle_size"]

    minimum_words = settings["minimum_words"]

    maximum_distance = (
        settings["maximum_hamming_distance"]
    )

    minimum_similarity = (
        settings["minimum_jaccard_similarity"]
    )

    stats = Counter()

    per_source = {}

    start = time.perf_counter()

    expected_total = sum(
        min(
            integrity["files"][path.name]["documents"],
            args.limit
        )
        if args.limit is not None
        else integrity["files"][path.name]["documents"]
        for path in files
    )

    worker = partial(
        fingerprint_document,
        shingle_size=shingle_size,
        minimum_words=minimum_words
    )

    context = mp.get_context("spawn")

    print("\nNANO NEAR-DUPLICATE DETECTION")
    print("Workers:", args.workers)
    print("Documents:", expected_total)
    print("Run directory:", run_dir)
    print("Mode: report only\n")

    try:

        with context.Pool(
            processes=args.workers
        ) as pool:

            with tqdm(
                total=expected_total,
                unit="doc",
                desc="Corpus scan"
            ) as progress:

                documents = stream_documents(
                    files,
                    args.limit
                )

                for batch in batches(
                    documents,
                    args.batch_size
                ):

                    results = pool.map(
                        worker,
                        batch,
                        chunksize=8
                    )

                    for record in results:

                        stats["scanned"] += 1

                        source_stats = (
                            per_source.setdefault(
                                record["filename"],
                                Counter()
                            )
                        )

                        source_stats["scanned"] += 1

                        if not record["eligible"]:

                            stats["ineligible"] += 1

                            source_stats[
                                "ineligible"
                            ] += 1

                            progress.update(1)

                            continue

                        stats["eligible"] += 1
                        source_stats["eligible"] += 1

                        current_shingles = None

                        for candidate in index.candidates(
                            record["fingerprint"],
                            maximum_distance
                        ):

                            stats[
                                "hamming_candidates"
                            ] += 1

                            if current_shingles is None:

                                current_shingles = (
                                    build_shingles(
                                        extract_words(
                                            record["text"]
                                        ),
                                        shingle_size
                                    )
                                )

                            candidate_text = reader.read(
                                candidate["filename"],
                                candidate["byte_offset"],
                                candidate["document_id"]
                            )

                            candidate_shingles = (
                                build_shingles(
                                    extract_words(
                                        candidate_text
                                    ),
                                    shingle_size
                                )
                            )

                            similarity = (
                                jaccard_similarity(
                                    current_shingles,
                                    candidate_shingles
                                )
                            )

                            stats[
                                "jaccard_comparisons"
                            ] += 1

                            if similarity < minimum_similarity:
                                continue

                            index.add_match(
                                candidate["document_id"],
                                record["document_id"],
                                candidate["split"],
                                record["split"],
                                candidate["hamming_distance"],
                                similarity
                            )

                            stats["matches"] += 1

                            source_stats["matches"] += 1

                            if (
                                candidate["split"]
                                != record["split"]
                            ):

                                stats[
                                    "cross_split_matches"
                                ] += 1

                            else:

                                stats[
                                    "same_split_matches"
                                ] += 1

                        # Index every eligible document,
                        # including documents with matches.

                        index.insert(
                            record["document_id"],
                            record["fingerprint"],
                            record["split"],
                            record["mixture"],
                            record["filename"],
                            record["byte_offset"],
                            record["word_count"]
                        )

                        if (
                            stats["scanned"]
                            % processing["commit_interval"]
                            == 0
                        ):

                            index.commit()

                        progress.update(1)

                    index.commit()

                    progress.set_postfix(
                        matches=stats["matches"],
                        cross=stats["cross_split_matches"]
                    )

        indexed_count = index.document_count()

        match_count = index.match_count()

        index.commit()

        matches_path = (
            run_dir / "matches.jsonl"
        )

        with matches_path.open(
            "w",
            encoding="utf-8"
        ) as output:

            cursor = index.connection.execute("""
                SELECT
                    first_id,
                    second_id,
                    first_split,
                    second_split,
                    hamming,
                    jaccard
                FROM matches
                ORDER BY first_id, second_id
            """)

            for row in cursor:

                output.write(
                    json.dumps({
                        "first_id": row[0],
                        "second_id": row[1],
                        "first_split": row[2],
                        "second_split": row[3],
                        "hamming_distance": row[4],
                        "jaccard_similarity": row[5],
                        "cross_split": row[2] != row[3]
                    }) + "\n"
                )

    finally:

        reader.close()
        index.close()

    print("\nRechecking original corpus hashes...")

    unchanged = all(
        sha256_file(path)
        == initial_hashes[path.name]
        for path in files
    )

    elapsed = time.perf_counter() - start

    checks = {
        "document_count_matches": (
            stats["scanned"] == expected_total
        ),
        "eligibility_accounting_matches": (
            stats["eligible"]
            + stats["ineligible"]
            == stats["scanned"]
        ),
        "index_count_matches": (
            indexed_count == stats["eligible"]
        ),
        "match_count_matches": (
            match_count == stats["matches"]
        ),
        "match_split_accounting_matches": (
            stats["same_split_matches"]
            + stats["cross_split_matches"]
            == match_count
        ),
        "original_corpus_unchanged": unchanged
    }

    report = {
        "project": "Nano",
        "phase": "5.2.3",
        "version": "1.0",
        "run_name": args.run_name,
        "test_mode": args.limit is not None,
        "mode": "report_only",
        "workers": args.workers,
        "batch_size": args.batch_size,
        "limit_per_file": args.limit,
        "settings": settings,
        "input_hashes": initial_hashes,
        "expected_documents": expected_total,
        "totals": {
            key: stats[key]
            for key in [
                "scanned",
                "eligible",
                "ineligible",
                "hamming_candidates",
                "jaccard_comparisons",
                "matches",
                "same_split_matches",
                "cross_split_matches"
            ]
        },
        "indexed_documents": indexed_count,
        "stored_matches": match_count,
        "per_file": {
            name: dict(values)
            for name, values in per_source.items()
        },
        "elapsed_seconds": round(elapsed, 3),
        "documents_per_second": round(
            stats["scanned"] / max(elapsed, 1e-9),
            2
        ),
        "database_bytes": (
            run_dir / "duplicates.sqlite"
        ).stat().st_size,
        "matches_sha256": sha256_file(matches_path),
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "limitations": [
            "Detection is lexical, not semantic.",
            "Short documents are not compared.",
            "Programming punctuation is ignored.",
            "Transliteration equivalents may be missed.",
            "Thresholds require accuracy calibration.",
            "Match counts represent pairs, not unique documents.",
            "No documents are removed.",
            "Interrupted runs require a new run name."
        ]
    }

    temporary = report_path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temporary.replace(report_path)

    print("\n" + "=" * 60)
    print("NANO NEAR-DUPLICATE REPORT")
    print("=" * 60)

    print(json.dumps(report, indent=4))

    print("\nReport:", report_path)
    print("Matches:", matches_path)

    if not report["all_checks_passed"]:
        raise RuntimeError(
            "Near-duplicate audit checks failed"
        )

    print("\nNEAR-DUPLICATE SCAN COMPLETE")


if __name__ == "__main__":
    main()