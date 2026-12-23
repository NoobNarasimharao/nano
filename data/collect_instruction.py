import os

os.environ.setdefault(
    "HF_HOME",
    os.path.abspath("datasets/cache")
)

import json
import hashlib
import argparse

from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
from data.clean import clean_text


def collect_math(target_mb):

    directory = Path("datasets/instruction")
    directory.mkdir(parents=True, exist_ok=True)

    output = directory / "mathematics.jsonl"
    partial = directory / "mathematics.partial"

    if output.exists():
        print("Mathematics instructions already collected.")
        return

    target_bytes = int(target_mb * 1024**2)

    print("Loading OpenMathInstruct-2...")

    dataset = load_dataset(
        "nvidia/OpenMathInstruct-2",
        split="train_1M",
        streaming=True
    )

    dataset = dataset.shuffle(
        seed=42,
        buffer_size=1000
    )

    seen = set()

    accepted = 0
    rejected = 0
    duplicates = 0
    total_bytes = 0

    progress = tqdm(
        total=target_bytes,
        unit="B",
        unit_scale=True,
        desc="Math instructions"
    )

    try:

        with open(
            partial,
            "w",
            encoding="utf-8"
        ) as file:

            for scanned, row in enumerate(
                dataset, start=1
            ):

                if scanned == 1:
                    print(
                        "Available fields:",
                        list(row),
                        flush=True
                    )

                    required = {
                        "problem",
                        "generated_solution"
                    }

                    if not required.issubset(row):
                        raise RuntimeError(
                            "Unexpected dataset schema"
                        )

                if scanned % 100 == 0:
                    progress.set_postfix(
                        scanned=scanned,
                        accepted=accepted,
                        rejected=rejected,
                        duplicates=duplicates
                    )

                question = clean_text(
                    row["problem"],
                    language="en",
                    min_chars=5,
                    max_chars=20000
                )

                answer = clean_text(
                    row["generated_solution"],
                    language="en",
                    min_chars=5,
                    max_chars=50000
                )

                if not question or not answer:
                    rejected += 1
                    continue

                group_id = hashlib.sha256(
                    question.encode("utf-8")
                ).hexdigest()

                digest = hashlib.sha256(
                    (question + "\0" + answer)
                    .encode("utf-8")
                ).hexdigest()

                if digest in seen:
                    duplicates += 1
                    continue

                seen.add(digest)

                record = {
                    "id": digest,
                    "group_id": group_id,
                    "source": "OpenMathInstruct-2",
                    "synthetic": True,
                    "language": "en",
                    "category": "mathematics",
                    "messages": [
                        {
                            "role": "user",
                            "content": question
                        },
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    ],
                    "expected_answer": str(
                        row.get("expected_answer", "")
                    )
                }

                line = json.dumps(
                    record,
                    ensure_ascii=False
                )

                file.write(line + "\n")

                size = len(
                    line.encode("utf-8")
                ) + 1

                total_bytes += size
                accepted += 1

                progress.update(size)

                if accepted % 1000 == 0:
                    file.flush()

                if total_bytes >= target_bytes:
                    break

        if accepted == 0:
            raise RuntimeError(
                "No valid records collected."
            )

        partial.replace(output)

    finally:
        progress.close()

    report = {
        "source": "OpenMathInstruct-2",
        "accepted": accepted,
        "rejected": rejected,
        "duplicates": duplicates,
        "size_mb": round(
            total_bytes / 1024**2, 2
        ),
        "target_reached": total_bytes >= target_bytes,
        "output": str(output)
    }

    report_dir = Path("datasets/reports")
    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        report_dir / "math_instruction.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\nCOLLECTION COMPLETE")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target-mb",
        type=float,
        default=50
    )

    args = parser.parse_args()

    if args.target_mb <= 0:
        parser.error(
            "Target must be positive"
        )

    collect_math(args.target_mb)