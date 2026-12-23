import json
import sqlite3
import argparse

from pathlib import Path
from tqdm import tqdm


def recover(source):

    directory = Path("datasets/corpus")

    partial = directory / f"{source}.partial"
    output = directory / f"{source}.jsonl"
    temporary = directory / f"{source}.recovering"

    if not partial.exists():
        print("No partial dataset found.")
        return

    if output.exists():
        print("Completed dataset already exists.")
        return

    database = sqlite3.connect(
        directory / "dedup.sqlite",
        timeout=120
    )

    database.execute(
        "PRAGMA busy_timeout=120000"
    )

    database.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            hash TEXT PRIMARY KEY,
            source TEXT NOT NULL
        )
    """)

    count = 0
    invalid = 0
    duplicates = 0
    total_bytes = 0

    try:

        database.execute(
            "DELETE FROM documents WHERE source=?",
            (source,)
        )

        with (
            open(partial, "rb") as reader,
            open(temporary, "w", encoding="utf-8") as writer
        ):

            for line in tqdm(
                reader,
                desc="Recovering dataset"
            ):

                try:

                    record = json.loads(line)

                    text = record["text"]
                    digest = record["id"]

                    if not isinstance(text, str):
                        raise ValueError("Invalid text")

                except (
                    ValueError,
                    KeyError,
                    TypeError
                ):

                    invalid += 1
                    continue

                cursor = database.execute(
                    """
                    INSERT OR IGNORE INTO documents
                    VALUES (?, ?)
                    """,
                    (digest, source)
                )

                if cursor.rowcount == 0:
                    duplicates += 1
                    continue

                writer.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                count += 1
                total_bytes += len(
                    text.encode("utf-8")
                )

        if count == 0:
            raise RuntimeError(
                "No valid documents recovered."
            )

        database.commit()

        temporary.replace(output)

        print("\nRECOVERY COMPLETE")
        print("Documents:", f"{count:,}")
        print("Invalid records:", invalid)
        print("Duplicates:", duplicates)

        print(
            "Recovered size:",
            round(total_bytes / 1024**2, 2),
            "MiB"
        )

        print("Saved:", output)
        print("Original partial file preserved.")

    finally:

        database.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        required=True
    )

    args = parser.parse_args()

    recover(args.source)