import os

os.environ.setdefault(
    "HF_HOME",
    os.path.abspath("datasets/cache")
)

import argparse
import json
import hashlib
import unicodedata
import sqlite3
import zipfile
import io

from pathlib import Path

import regex

from huggingface_hub import hf_hub_download
from tqdm import tqdm


REPOSITORY = "ai4bharat/Aksharantar"

FILENAME = "tel.zip"

OUTPUT = Path(
    "datasets/tinglish/lexicon/aksharantar.jsonl"
)

TELUGU_PATTERN = regex.compile(
    r"[\p{Script=Telugu}\p{M}]+"
)

ROMAN_PATTERN = regex.compile(
    r"[a-zA-Z]+(?:[-'][a-zA-Z]+)*"
)


def normalize(value):

    return unicodedata.normalize(
        "NFC",
        str(value or "").strip()
    )


def download_archive():

    print("=" * 60)
    print("DOWNLOADING TELUGU AKSHARANTAR")
    print("=" * 60)

    archive = hf_hub_download(
        repo_id=REPOSITORY,
        repo_type="dataset",
        filename=FILENAME,
        cache_dir="datasets/cache/hub"
    )

    print("Archive:", archive)

    print(
        "Archive size MiB:",
        round(
            Path(archive).stat().st_size
            / 1024**2,
            2
        )
    )

    return archive


def find_training_file(archive):

    print("\nArchive contents:")

    for name in archive.namelist():

        print(" ", name)

    candidates = []

    for name in archive.namelist():

        filename = Path(name).name.lower()

        if (
            "train" in filename
            and filename.endswith(
                (".json", ".jsonl")
            )
            and not name.startswith("__MACOSX/")
        ):

            candidates.append(name)

    if len(candidates) != 1:

        raise RuntimeError(
            f"Expected one training file, found: "
            f"{candidates}"
        )

    selected = candidates[0]

    print("\nSelected training file:", selected)

    return selected


def read_training_rows(archive_path):

    with zipfile.ZipFile(
        archive_path,
        "r"
    ) as archive:

        training_file = find_training_file(
            archive
        )

        with archive.open(
            training_file,
            "r"
        ) as binary_file:

            with io.TextIOWrapper(
                binary_file,
                encoding="utf-8-sig"
            ) as file:

                for line_number, line in enumerate(
                    file,
                    start=1
                ):

                    line = line.strip()

                    if not line:
                        continue

                    try:

                        record = json.loads(line)

                    except json.JSONDecodeError as error:

                        raise RuntimeError(
                            f"Invalid JSONL at line "
                            f"{line_number}: {error}"
                        ) from error

                    if not isinstance(record, dict):

                        raise RuntimeError(
                            "Expected a JSON object "
                            "on each line"
                        )

                    yield record


def collect(max_pairs):

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if OUTPUT.exists():

        print("Dataset already exists:", OUTPUT)
        return

    archive_path = download_archive()

    partial = OUTPUT.with_suffix(".partial")

    database_path = OUTPUT.with_suffix(".sqlite")

    database = sqlite3.connect(
        database_path,
        timeout=120
    )

    database.execute(
        "PRAGMA journal_mode=WAL"
    )

    database.execute(
        "PRAGMA synchronous=NORMAL"
    )

    database.execute(
        "PRAGMA busy_timeout=120000"
    )

    database.execute(
        """
        CREATE TABLE IF NOT EXISTS pairs (
            id TEXT PRIMARY KEY
        )
        """
    )

    database.execute("DELETE FROM pairs")
    database.commit()

    accepted = 0
    rejected = 0
    duplicates = 0
    scanned = 0

    progress = tqdm(
        total=max_pairs,
        desc="Aksharantar pairs",
        unit="pair"
    )

    rows = read_training_rows(
        archive_path
    )

    try:

        with partial.open(
            "w",
            encoding="utf-8",
            newline="\n"
        ) as file:

            for scanned, row in enumerate(
                rows,
                start=1
            ):

                if scanned == 1:

                    print("\nAvailable fields:", list(row))

                    required = {
                        "native word",
                        "english word"
                    }

                    if not required.issubset(row):

                        raise RuntimeError(
                            "Unexpected dataset schema"
                        )

                    print(
                        "First native word:",
                        row["native word"]
                    )

                    print(
                        "First Romanized word:",
                        row["english word"]
                    )

                native = normalize(
                    row.get("native word")
                )

                roman = normalize(
                    row.get("english word")
                ).lower()

                if (
                    not native
                    or not roman
                    or len(native) > 100
                    or len(roman) > 100
                    or not TELUGU_PATTERN.fullmatch(native)
                    or not ROMAN_PATTERN.fullmatch(roman)
                ):

                    rejected += 1
                    continue

                digest = hashlib.sha256(
                    (native + "\0" + roman).encode(
                        "utf-8"
                    )
                ).hexdigest()

                cursor = database.execute(
                    """
                    INSERT OR IGNORE
                    INTO pairs VALUES (?)
                    """,
                    (digest,)
                )

                if cursor.rowcount == 0:

                    duplicates += 1
                    continue

                record = {

                    "id": digest,

                    "native": native,

                    "roman": roman,

                    "language": "te-Latn",

                    "repository": REPOSITORY,

                    "original_source": row.get(
                        "source"
                    ),

                    "original_id": row.get(
                        "unique_identifier"
                    ),

                    "score": row.get("score"),

                    "split": "train"
                }

                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                accepted += 1

                progress.update(1)

                if accepted % 1000 == 0:

                    database.commit()
                    file.flush()

                    progress.set_postfix(
                        scanned=scanned,
                        rejected=rejected,
                        duplicates=duplicates
                    )

                if accepted >= max_pairs:

                    break

        database.commit()

        if accepted == 0:

            raise RuntimeError(
                "No valid Telugu pairs collected"
            )

        partial.replace(OUTPUT)

    finally:

        rows.close()
        progress.close()
        database.close()

    report = {

        "repository": REPOSITORY,

        "archive": FILENAME,

        "split": "train",

        "scanned": scanned,

        "accepted": accepted,

        "rejected": rejected,

        "duplicates": duplicates,

        "target_reached": (
            accepted >= max_pairs
        ),

        "size_mib": round(
            OUTPUT.stat().st_size / 1024**2,
            2
        ),

        "output": str(OUTPUT)
    }

    report_path = Path(
        "datasets/reports/aksharantar.json"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("COLLECTION COMPLETE")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Collect Telugu Aksharantar "
            "transliteration pairs"
        )
    )

    parser.add_argument(
        "--max-pairs",
        type=int,
        default=500000
    )

    args = parser.parse_args()

    if args.max_pairs <= 0:

        parser.error(
            "--max-pairs must be positive"
        )

    collect(args.max_pairs)