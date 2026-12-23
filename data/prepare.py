import json
import yaml
import hashlib
import argparse

from pathlib import Path
from tqdm import tqdm


def validation_split(
    document_id,
    ratio
):

    digest = hashlib.sha256(
        document_id.encode("utf-8")
    ).digest()

    number = int.from_bytes(
        digest[:8], "big"
    )

    return number / 2**64 < ratio


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tokenizer-sample-mb",
        type=float,
        default=10
    )

    args = parser.parse_args()

    with open(
        "configs/datasets.yaml",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    source_dir = Path(
        config["output_dir"]
    )

    output_dir = Path(
        config["processed_dir"]
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    files = sorted(
        source_dir.glob("*.jsonl")
    )

    if not files:

        raise RuntimeError(
            "Collect datasets first."
        )

    sample_limit = int(
        args.tokenizer_sample_mb
        * 1024 * 1024
    )

    statistics = {}

    tokenizer_path = (
        output_dir / "tokenizer_corpus.txt"
    )

    with open(
        tokenizer_path,
        "w",
        encoding="utf-8"
    ) as tokenizer_file:

        for path in files:

            name = path.stem

            train_count = 0
            val_count = 0

            train_bytes = 0
            val_bytes = 0

            sample_bytes = 0

            with (
                open(
                    path,
                    encoding="utf-8"
                ) as source,

                open(
                    output_dir / f"{name}_train.jsonl",
                    "w",
                    encoding="utf-8"
                ) as train,

                open(
                    output_dir / f"{name}_val.jsonl",
                    "w",
                    encoding="utf-8"
                ) as val
            ):

                for line in tqdm(
                    source,
                    desc=name
                ):

                    record = json.loads(line)

                    text = record["text"]

                    size = len(
                        text.encode("utf-8")
                    )

                    # Group programming files by repository
                    # to reduce train/validation leakage.

                    group_id = record.get(
                        "original_repo_name",
                        record["id"]
                    )

                    is_val = validation_split(
                        group_id,
                        config["validation_ratio"]
                    )

                    if is_val:

                        val.write(line)

                        val_count += 1
                        val_bytes += size

                    else:

                        train.write(line)

                        train_count += 1
                        train_bytes += size

                        if sample_bytes < sample_limit:

                            tokenizer_file.write(
                                text + "\n"
                            )

                            sample_bytes += size

            statistics[name] = {
                "train_documents": train_count,
                "validation_documents": val_count,

                "train_mb": round(
                    train_bytes / 1024**2, 2
                ),

                "validation_mb": round(
                    val_bytes / 1024**2, 2
                ),

                "tokenizer_sample_mb": round(
                    sample_bytes / 1024**2, 2
                )
            }

    with open(
        output_dir / "statistics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            statistics,
            file,
            indent=4
        )

    print(
        json.dumps(
            statistics,
            indent=4
        )
    )


if __name__ == "__main__":

    main()