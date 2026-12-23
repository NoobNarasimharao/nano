import argparse
import hashlib
import json
import random
import sqlite3

from pathlib import Path

from tqdm import tqdm

from data.transliterate import TeluguTransliterator


SOURCES = [
    Path("datasets/processed/telugu_train.jsonl"),
    Path("datasets/processed/telugu_indiccorp_train.jsonl")
]


LEXICON = Path(
    "datasets/tinglish/lexicon/aksharantar.jsonl"
)


def generate(target_mb, seed):

    for source in SOURCES:

        if not source.exists():

            raise FileNotFoundError(source)

    transliterator = TeluguTransliterator(
        lexicon_path=LEXICON,
        seed=seed
    )

    rng = random.Random(seed)

    output = Path(
        "datasets/tinglish/synthetic/"
        "tinglish_train.jsonl"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if output.exists():

        print("Output already exists:", output)
        return

    partial = output.with_suffix(".partial")

    database = sqlite3.connect(
        output.with_suffix(".sqlite")
    )

    database.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY
        )
        """
    )

    database.execute("DELETE FROM documents")
    database.commit()

    target_bytes = int(
        target_mb * 1024**2
    )

    source_target = (
        target_bytes // len(SOURCES)
    )

    total_bytes = 0
    accepted = 0
    duplicates = 0
    rejected = 0

    source_reports = {}

    progress = tqdm(
        total=target_bytes,
        unit="B",
        unit_scale=True,
        desc="Generating Tinglish"
    )

    try:

        with partial.open(
            "w",
            encoding="utf-8",
            newline="\n"
        ) as destination:

            for source in SOURCES:

                source_bytes = 0
                source_count = 0

                with source.open(
                    "r",
                    encoding="utf-8"
                ) as file:

                    for line in file:

                        original = json.loads(line)

                        native = original["text"]

                        if len(native.strip()) < 50:

                            rejected += 1
                            continue

                        informal = rng.random() < 0.5

                        roman = transliterator.transliterate(
                            native,
                            informal=informal,
                            variation_probability=0.3
                        )

                        if (
                            len(roman.strip()) < 50
                            or roman == native
                        ):

                            rejected += 1
                            continue

                        digest = hashlib.sha256(
                            roman.encode("utf-8")
                        ).hexdigest()

                        cursor = database.execute(
                            """
                            INSERT OR IGNORE
                            INTO documents VALUES (?)
                            """,
                            (digest,)
                        )

                        if cursor.rowcount == 0:

                            duplicates += 1
                            continue

                        record = {
                            "id": digest,
                            "text": roman,
                            "language": "te-Latn",
                            "category": "romanized_telugu",
                            "source": "synthetic_tinglish",
                            "synthetic": True,
                            "informal": informal,
                            "parent_id": original["id"],
                            "group_id": original["id"],
                            "parent_source": original.get(
                                "source"
                            ),
                            "repository": original.get(
                                "repository"
                            ),
                            "license": original.get(
                                "license"
                            ),
                            "original_url": original.get(
                                "original_url"
                            ),
                            "split": "train"
                        }

                        destination.write(
                            json.dumps(
                                record,
                                ensure_ascii=False
                            ) + "\n"
                        )

                        size = len(
                            roman.encode("utf-8")
                        )

                        source_bytes += size
                        total_bytes += size

                        accepted += 1
                        source_count += 1

                        progress.update(size)

                        if accepted % 1000 == 0:

                            destination.flush()
                            database.commit()

                            progress.set_postfix(
                                accepted=accepted,
                                duplicates=duplicates,
                                rejected=rejected
                            )

                        if source_bytes >= source_target:
                            break

                source_reports[source.stem] = {
                    "documents": source_count,
                    "text_mib": round(
                        source_bytes / 1024**2,
                        2
                    )
                }

        database.commit()

        if accepted == 0:

            raise RuntimeError(
                "No documents generated"
            )

        partial.replace(output)

    finally:

        progress.close()
        database.close()

    report = {
        "accepted": accepted,
        "rejected": rejected,
        "duplicates": duplicates,
        "text_mib": round(
            total_bytes / 1024**2,
            2
        ),
        "target_reached": (
            total_bytes >= target_bytes
        ),
        "synthetic": True,
        "seed": seed,
        "sources": source_reports,
        "output": str(output)
    }

    report_path = Path(
        "datasets/reports/tinglish_generation.json"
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

    print("\nGENERATION COMPLETE")

    print(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target-mb",
        type=float,
        default=50
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.target_mb <= 0:

        parser.error(
            "--target-mb must be positive"
        )

    generate(
        args.target_mb,
        args.seed
    )