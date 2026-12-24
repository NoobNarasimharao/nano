import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import sqlite3
import time

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from tqdm import tqdm

from data.minhash import minhash, band_keys
from data.simhash import extract_words, build_shingles


VERSION = "1.0"

SIGNATURE_SIZE = 128
SHINGLE_SIZE = 3
MINIMUM_WORDS = 20
SEED = 42

REVIEW_THRESHOLD = 0.70
HIGH_THRESHOLD = 0.85


def sha256_file(path):

    with Path(path).open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def exact_shingles(text):

    words = extract_words(text)

    return set(
        build_shingles(
            words,
            SHINGLE_SIZE
        )
    )


def exact_jaccard(first, second):

    if not first or not second:
        return 0.0

    intersection = len(first & second)

    union = len(first) + len(second) - intersection

    return intersection / union


def prepare_bands(text, bands):

    result = minhash(
        text,
        shingle_size=SHINGLE_SIZE,
        minimum_words=MINIMUM_WORDS,
        signature_size=SIGNATURE_SIZE,
        seed=SEED
    )

    if not result.eligible:
        return []

    return [
        (int(number), str(key))

        for number, key in band_keys(
            result.signature,
            bands=bands
        )
    ]


def stream_documents(files, limit=None):

    for path in files:

        split = (
            "val"
            if path.stem.endswith("_val")
            else "train"
        )

        count = 0

        with path.open("rb") as f:

            while limit is None or count < limit:

                offset = f.tell()

                line = f.readline()

                if not line:
                    break

                record = json.loads(line)

                document_id = record["id"]
                text = record["text"]

                if not isinstance(document_id, str):
                    raise ValueError("Invalid document ID")

                if not isinstance(text, str):
                    raise ValueError("Invalid document text")

                yield {
                    "id": document_id,
                    "text": text,
                    "filename": path.name,
                    "byte_offset": offset,
                    "split": split
                }

                count += 1


class CorpusReader:

    def __init__(self, root):

        self.root = Path(root)

        self.handles = {}

    @lru_cache(maxsize=128)
    def shingles(self, filename, offset, expected_id):

        if filename not in self.handles:

            self.handles[filename] = (
                self.root / filename
            ).open("rb")

        f = self.handles[filename]

        f.seek(offset)

        record = json.loads(f.readline())

        if record["id"] != expected_id:

            raise RuntimeError(
                "Corpus offset integrity failure"
            )

        return exact_shingles(
            record["text"]
        )

    def close(self):

        self.shingles.cache_clear()

        for handle in self.handles.values():

            handle.close()

        self.handles.clear()


def open_database(path):

    db = sqlite3.connect(
        path,
        timeout=60
    )

    db.execute("PRAGMA journal_mode=WAL")

    db.execute("PRAGMA synchronous=FULL")

    db.execute("PRAGMA cache_size=-65536")

    db.execute("PRAGMA temp_store=MEMORY")

    db.execute("PRAGMA foreign_keys=ON")

    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS documents (
            seq INTEGER PRIMARY KEY,
            document_id TEXT NOT NULL UNIQUE,
            filename TEXT NOT NULL,
            byte_offset INTEGER NOT NULL,
            split TEXT NOT NULL,
            eligible INTEGER NOT NULL,
            candidate_count INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS bands (
            band_number INTEGER NOT NULL,
            band_key TEXT NOT NULL,
            seq INTEGER NOT NULL,

            PRIMARY KEY (
                band_number,
                band_key,
                seq
            ),

            FOREIGN KEY (seq)
                REFERENCES documents(seq)
        ) WITHOUT ROWID;

        CREATE TABLE IF NOT EXISTS matches (
            first_seq INTEGER NOT NULL,
            second_seq INTEGER NOT NULL,
            jaccard REAL NOT NULL,

            PRIMARY KEY (
                first_seq,
                second_seq
            ),

            FOREIGN KEY (first_seq)
                REFERENCES documents(seq),

            FOREIGN KEY (second_seq)
                REFERENCES documents(seq)
        ) WITHOUT ROWID;
        """
    )

    return db


def initialize_run(db, settings, resume):

    serialized = json.dumps(
        settings,
        sort_keys=True
    )

    row = db.execute(
        """
        SELECT value
        FROM metadata
        WHERE key = 'settings'
        """
    ).fetchone()

    if row is None:

        if resume:
            raise RuntimeError(
                "No existing run settings found"
            )

        with db:

            db.execute(
                """
                INSERT INTO metadata
                VALUES ('settings', ?)
                """,
                (serialized,)
            )

    else:

        if not resume:

            raise RuntimeError(
                "Run already exists. Use --resume."
            )

        if row[0] != serialized:

            raise RuntimeError(
                "Resume settings do not match "
                "the original run"
            )


def committed_documents(db):

    return db.execute(
        """
        SELECT COALESCE(MAX(seq), 0)
        FROM documents
        """
    ).fetchone()[0]


def retrieve_candidates(db, keys):

    if not keys:
        return []

    placeholders = ",".join(
        "(?, ?)" for _ in keys
    )

    parameters = [
        value
        for pair in keys
        for value in pair
    ]

    sql = f"""
        WITH query_bands (
            band_number,
            band_key
        ) AS (
            VALUES {placeholders}
        )

        SELECT DISTINCT
            d.seq,
            d.document_id,
            d.filename,
            d.byte_offset

        FROM query_bands q

        JOIN bands b
            ON b.band_number = q.band_number
            AND b.band_key = q.band_key

        JOIN documents d
            ON d.seq = b.seq

        ORDER BY d.seq
    """

    return db.execute(
        sql,
        parameters
    ).fetchall()


def write_batch(
    db,
    documents,
    prepared_keys,
    read_shingles,
    start
):

    if len(documents) != len(prepared_keys):

        raise ValueError(
            "Batch size mismatch"
        )

    match_count = 0

    with db:

        db.execute("BEGIN IMMEDIATE")

        if committed_documents(db) != start:

            raise RuntimeError(
                "Database progress changed unexpectedly"
            )

        for index, (doc, keys) in enumerate(
            zip(documents, prepared_keys),
            start=start + 1
        ):

            candidates = retrieve_candidates(
                db,
                keys
            )

            db.execute(
                """
                INSERT INTO documents (
                    seq,
                    document_id,
                    filename,
                    byte_offset,
                    split,
                    eligible,
                    candidate_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    index,
                    doc["id"],
                    doc["filename"],
                    doc["byte_offset"],
                    doc["split"],
                    int(bool(keys)),
                    len(candidates)
                )
            )

            if candidates:

                current = exact_shingles(
                    doc["text"]
                )

                matches = []

                for candidate in candidates:

                    seq, doc_id, filename, offset = candidate

                    previous = read_shingles(
                        filename,
                        offset,
                        doc_id
                    )

                    similarity = exact_jaccard(
                        current,
                        previous
                    )

                    if similarity >= REVIEW_THRESHOLD:

                        matches.append(
                            (
                                seq,
                                index,
                                similarity
                            )
                        )

                db.executemany(
                    """
                    INSERT INTO matches
                    VALUES (?, ?, ?)
                    """,
                    matches
                )

                match_count += len(matches)

            db.executemany(
                """
                INSERT INTO bands
                VALUES (?, ?, ?)
                """,
                [
                    (number, key, index)

                    for number, key in keys
                ]
            )

    return match_count


def export_matches(db, output):

    temporary = output.with_suffix(
        ".jsonl.tmp"
    )

    query = """
        SELECT
            a.document_id,
            b.document_id,
            a.split,
            b.split,
            a.filename,
            b.filename,
            m.jaccard

        FROM matches m

        JOIN documents a
            ON a.seq = m.first_seq

        JOIN documents b
            ON b.seq = m.second_seq

        ORDER BY m.first_seq, m.second_seq
    """

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as f:

        for row in db.execute(query):

            result = {
                "first_id": row[0],
                "second_id": row[1],
                "first_split": row[2],
                "second_split": row[3],
                "first_file": row[4],
                "second_file": row[5],
                "jaccard_similarity": row[6],
                "cross_split": row[2] != row[3],

                "confidence": (
                    "high_similarity"
                    if row[6] >= HIGH_THRESHOLD
                    else "review"
                )
            }

            f.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

    temporary.replace(output)


def create_report(
    db,
    settings,
    elapsed,
    output
):

    documents, eligible, candidates = db.execute(
        """
        SELECT
            COUNT(*),
            COALESCE(SUM(eligible), 0),
            COALESCE(SUM(candidate_count), 0)

        FROM documents
        """
    ).fetchone()

    matches = db.execute(
        "SELECT COUNT(*) FROM matches"
    ).fetchone()[0]

    high_similarity = db.execute(
        """
        SELECT COUNT(*)
        FROM matches
        WHERE jaccard >= ?
        """,
        (HIGH_THRESHOLD,)
    ).fetchone()[0]

    cross_split = db.execute(
        """
        SELECT COUNT(*)

        FROM matches m

        JOIN documents a
            ON a.seq = m.first_seq

        JOIN documents b
            ON b.seq = m.second_seq

        WHERE a.split != b.split
        """
    ).fetchone()[0]

    report = {
        "project": "Nano",
        "phase": "5.2.3B.2",
        "version": VERSION,
        "algorithm": "minhash_lsh",
        "settings": settings,
        "documents": documents,
        "eligible_documents": eligible,
        "ineligible_documents": documents - eligible,
        "candidate_pairs": candidates,
        "matched_pairs": matches,
        "high_similarity_pairs": high_similarity,
        "review_pairs": matches - high_similarity,
        "cross_split_pairs": cross_split,
        "elapsed_this_session_seconds": round(elapsed, 3),
        "documents_deleted": 0,
        "completed": True
    }

    temporary = output.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temporary.replace(output)

    return report


def run(args):

    # Reuse the existing corpus verifier.
    from data.detect_duplicates import verify_inputs

    started = time.perf_counter()

    root = Path("datasets/audited")

    report_dir = Path("datasets/reports")

    files = sorted(
        root.glob("*.jsonl"),
        key=lambda path: (
            not path.stem.endswith("_val"),
            path.name
        )
    )

    if not files:
        raise FileNotFoundError(root)

    print("Verifying input corpus...")

    integrity, _ = verify_inputs(
        root,
        files,
        report_dir
    )

    expected = sum(
        min(
            integrity["files"][path.name]["documents"],
            args.limit
        )
        if args.limit is not None
        else integrity["files"][path.name]["documents"]

        for path in files
    )

    file_hashes = {
        path.name: sha256_file(path)
        for path in files
    }

    settings = {
        "version": VERSION,
        "seed": SEED,
        "signature_size": SIGNATURE_SIZE,
        "bands": args.bands,
        "rows_per_band": (
            SIGNATURE_SIZE // args.bands
        ),
        "shingle_size": SHINGLE_SIZE,
        "minimum_words": MINIMUM_WORDS,
        "review_threshold": REVIEW_THRESHOLD,
        "high_threshold": HIGH_THRESHOLD,
        "validation_first": True,
        "limit_per_file": args.limit,
        "expected_documents": expected,
        "file_order": [
            path.name for path in files
        ],
        "file_hashes": file_hashes,
        "tokenizer_sha256": integrity["tokenizer_sha256"],
        "implementation_sha256": sha256_file(__file__),
        "minhash_sha256": sha256_file("data/minhash.py"),
        "simhash_sha256": sha256_file("data/simhash.py")
    }

    run_dir = (
        Path("datasets/audit_index")
        / args.run_name
    )

    if run_dir.exists() and not args.resume:

        raise FileExistsError(
            f"{run_dir} already exists. "
            "Use another run name or --resume."
        )

    run_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    db_path = run_dir / "duplicates.sqlite"

    if args.resume and not db_path.exists():

        raise FileNotFoundError(db_path)

    db = open_database(db_path)

    reader = CorpusReader(root)

    executor = None

    try:

        initialize_run(
            db,
            settings,
            args.resume
        )

        processed = committed_documents(db)

        if processed > expected:

            raise RuntimeError(
                "Unexpected database document count"
            )

        print("\n" + "=" * 60)
        print("NANO PRODUCTION MINHASH INDEX")
        print("=" * 60)

        print("Documents:", expected)
        print("Already committed:", processed)
        print("Workers:", args.workers)
        print("Bands:", args.bands)
        print("Batch size:", args.batch_size)
        print("Database:", db_path)

        documents = itertools.islice(
            stream_documents(
                files,
                args.limit
            ),
            processed,
            None
        )

        if args.workers > 1:

            executor = ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=mp.get_context("spawn")
            )

        with tqdm(
            total=expected,
            initial=processed,
            desc="MinHash indexing",
            unit="doc"
        ) as progress:

            while True:

                batch = list(
                    itertools.islice(
                        documents,
                        args.batch_size
                    )
                )

                if not batch:
                    break

                texts = [
                    doc["text"]
                    for doc in batch
                ]

                if executor is None:

                    prepared = [
                        prepare_bands(text, args.bands)
                        for text in texts
                    ]

                else:

                    prepared = list(
                        executor.map(
                            prepare_bands,
                            texts,
                            itertools.repeat(args.bands),
                            chunksize=8
                        )
                    )

                matches = write_batch(
                    db,
                    batch,
                    prepared,
                    reader.shingles,
                    processed
                )

                processed += len(batch)

                progress.update(len(batch))

                progress.set_postfix(
                    batch_matches=matches
                )

        if processed != expected:

            raise RuntimeError(
                "Final document count mismatch"
            )

        print("\nRechecking corpus hashes...")

        for path in files:

            if sha256_file(path) != file_hashes[path.name]:

                raise RuntimeError(
                    f"Corpus changed: {path.name}"
                )

        print("Checking SQLite integrity...")

        result = db.execute(
            "PRAGMA quick_check"
        ).fetchone()[0]

        if result != "ok":

            raise RuntimeError(result)

        export_matches(
            db,
            run_dir / "matches.jsonl"
        )

        report = create_report(
            db,
            settings,
            time.perf_counter() - started,
            run_dir / "report.json"
        )

        print("\n" + "=" * 60)
        print("MINHASH INDEX COMPLETE")
        print("=" * 60)

        print(
            json.dumps(
                report,
                indent=4
            )
        )

        print(
            "\nReport:",
            run_dir / "report.json"
        )

    except KeyboardInterrupt:

        print(
            "\nInterrupted. "
            "Committed batches are preserved."
        )

        print(
            "Resume using the same arguments "
            "and --resume."
        )

        raise SystemExit(130)

    finally:

        if executor is not None:

            executor.shutdown(
                wait=True,
                cancel_futures=True
            )

        reader.close()

        db.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bands",
        type=int,
        choices=[8, 16, 32],
        default=16
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=8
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

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    if args.workers < 1:

        parser.error(
            "Workers must be positive"
        )

    if args.batch_size < 1:

        parser.error(
            "Batch size must be positive"
        )

    if args.limit is not None and args.limit < 1:

        parser.error(
            "Limit must be positive"
        )

    if (
        Path(args.run_name).name != args.run_name
        or args.run_name in {".", "..", ""}
    ):

        parser.error("Invalid run name")

    run(args)


if __name__ == "__main__":

    main()