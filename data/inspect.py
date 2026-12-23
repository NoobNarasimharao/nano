import json

from pathlib import Path
from collections import Counter


def main():

    directory = Path("datasets/corpus")

    files = sorted(
        directory.glob("*.jsonl")
    )

    if not files:

        print("No datasets found.")
        return

    total_documents = 0
    total_bytes = 0

    for path in files:

        documents = 0
        text_bytes = 0
        characters = 0

        languages = Counter()
        licenses = Counter()

        with open(
            path,
            encoding="utf-8"
        ) as file:

            for line in file:

                record = json.loads(line)

                text = record["text"]

                documents += 1

                characters += len(text)

                text_bytes += len(
                    text.encode("utf-8")
                )

                languages[
                    record["language"]
                ] += 1

                licenses[
                    record["license"]
                ] += 1

        total_documents += documents
        total_bytes += text_bytes

        print("\n" + "=" * 50)

        print("Dataset:", path.stem)
        print("Documents:", f"{documents:,}")

        print(
            "Text size:",
            round(text_bytes / 1024**2, 2),
            "MB"
        )

        print(
            "Average characters:",
            round(
                characters / max(documents, 1)
            )
        )

        print("Languages:", dict(languages))
        print("Licenses:", dict(licenses))

    print("\n" + "=" * 50)
    print("NANO CORPUS SUMMARY")
    print("=" * 50)

    print(
        "Total documents:",
        f"{total_documents:,}"
    )

    print(
        "Total text:",
        round(total_bytes / 1024**2, 2),
        "MB"
    )


if __name__ == "__main__":

    main()