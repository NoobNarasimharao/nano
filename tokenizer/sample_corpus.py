import argparse
import json

from pathlib import Path


def create_sample(target_mb, output):

    directory = Path("datasets/processed")

    sources = sorted(
        directory.glob("*_train.jsonl")
    )

    if not sources:

        raise RuntimeError(
            "No training datasets found"
        )

    target_bytes = int(
        target_mb * 1024**2
    )

    bytes_per_source = (
        target_bytes // len(sources)
    )

    output = Path(output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total = 0

    report = {}

    print("=" * 60)
    print("NANO BALANCED CORPUS SAMPLER")
    print("=" * 60)

    print("Target MiB:", target_mb)
    print("Sources:", len(sources))

    print(
        "MiB per source:",
        round(bytes_per_source / 1024**2, 3)
    )

    with output.open(
        "w",
        encoding="utf-8",
        newline="\n"
    ) as destination:

        for source in sources:

            written = 0
            documents = 0

            with source.open(
                "r",
                encoding="utf-8"
            ) as file:

                for line in file:

                    record = json.loads(line)

                    text = record["text"] + "\n\n"

                    size = len(
                        text.encode("utf-8")
                    )

                    if (
                        written + size
                        > bytes_per_source
                    ):

                        continue

                    destination.write(text)

                    written += size
                    documents += 1

                    if (
                        written >=
                        bytes_per_source * 0.995
                    ):

                        break

            total += written

            report[source.stem] = {

                "documents": documents,

                "bytes": written,

                "size_mib": round(
                    written / 1024**2,
                    3
                )
            }

            print(
                source.stem,
                "| Documents:", documents,
                "| MiB:",
                round(written / 1024**2, 3)
            )

    summary = {

        "target_mib": target_mb,

        "actual_mib": round(
            total / 1024**2,
            3
        ),

        "total_documents": sum(
            item["documents"]
            for item in report.values()
        ),

        "sources": report,

        "output": str(output)
    }

    report_path = output.with_suffix(
        ".report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nSample created:", output)

    print(
        "Total MiB:",
        round(total / 1024**2, 3)
    )

    print("Report saved:", report_path)


def main():

    parser = argparse.ArgumentParser(
        description="Create balanced Nano corpus samples"
    )

    parser.add_argument(
        "--size-mb",
        type=float,
        required=True
    )

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    if args.size_mb <= 0:

        parser.error(
            "--size-mb must be positive"
        )

    create_sample(
        args.size_mb,
        args.output
    )


if __name__ == "__main__":

    main()