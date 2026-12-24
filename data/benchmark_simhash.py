import argparse
import json
import time

from pathlib import Path

import psutil
import yaml

from tqdm import tqdm

from data.simhash import simhash


CONFIG_PATH = Path(
    "configs/quality_audit.yaml"
)

REPORT_PATH = Path(
    "datasets/reports/simhash_benchmark.json"
)


def benchmark_file(
    path,
    limit,
    shingle_size,
    minimum_words
):

    process = psutil.Process()

    documents = 0
    eligible = 0
    skipped = 0
    words = 0
    text_bytes = 0
    total_shingles = 0

    peak_ram = process.memory_info().rss

    start = time.perf_counter()

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in tqdm(
            file,
            total=limit,
            desc=path.name,
            unit="doc"
        ):

            if documents >= limit:
                break

            record = json.loads(line)

            text = record["text"]

            result = simhash(
                text,
                shingle_size=shingle_size,
                minimum_words=minimum_words
            )

            documents += 1
            words += result.word_count

            text_bytes += len(
                text.encode("utf-8")
            )

            total_shingles += result.shingle_count

            if result.eligible:
                eligible += 1
            else:
                skipped += 1

            if documents % 100 == 0:

                peak_ram = max(
                    peak_ram,
                    process.memory_info().rss
                )

    elapsed = time.perf_counter() - start

    peak_ram = max(
        peak_ram,
        process.memory_info().rss
    )

    return {
        "file": path.name,
        "documents": documents,
        "eligible": eligible,
        "skipped": skipped,
        "words": words,
        "shingles": total_shingles,
        "text_bytes": text_bytes,
        "seconds": round(elapsed, 4),
        "documents_per_second": round(
            documents / max(elapsed, 1e-9),
            2
        ),
        "words_per_second": round(
            words / max(elapsed, 1e-9),
            2
        ),
        "text_mib_per_second": round(
            text_bytes
            / 1024**2
            / max(elapsed, 1e-9),
            4
        ),
        "sampled_peak_ram_mib": round(
            peak_ram / 1024**2,
            2
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=1000
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be positive")

    config = yaml.safe_load(
        CONFIG_PATH.read_text(
            encoding="utf-8"
        )
    )

    settings = config["near_duplicate"]

    if settings["hash_bits"] != 64:
        raise ValueError(
            "Only 64-bit SimHash is supported"
        )

    input_dir = Path(
        config["paths"]["input_dir"]
    )

    files = sorted(
        input_dir.glob("*_train.jsonl")
    )

    if not files:
        raise RuntimeError(
            "No training corpus files found"
        )

    results = []

    print("=" * 60)
    print("NANO SIMHASH CPU BENCHMARK")
    print("=" * 60)

    print("Workers: 1")
    print("Documents per source:", args.limit)
    print("Shingle size:", settings["shingle_size"])

    for path in files:

        result = benchmark_file(
            path,
            args.limit,
            settings["shingle_size"],
            settings["minimum_words"]
        )

        results.append(result)

        print(
            f"\n{path.name}: "
            f"{result['documents_per_second']} docs/sec"
        )

    total_documents = sum(
        r["documents"] for r in results
    )

    total_seconds = sum(
        r["seconds"] for r in results
    )

    total_eligible = sum(
        r["eligible"] for r in results
    )

    total_skipped = sum(
        r["skipped"] for r in results
    )

    throughput = (
        total_documents
        / max(total_seconds, 1e-9)
    )

    report = {
        "project": "Nano",
        "phase": "5.2.2",
        "algorithm": "custom_simhash64",
        "workers": 1,
        "sampling": "first_n_documents_per_training_file",
        "documents_per_source": args.limit,
        "shingle_size": settings["shingle_size"],
        "minimum_words": settings["minimum_words"],
        "results": results,
        "totals": {
            "documents": total_documents,
            "eligible": total_eligible,
            "skipped": total_skipped,
            "seconds": round(total_seconds, 4),
            "documents_per_second": round(
                throughput,
                2
            ),
            "estimated_full_corpus_hours": round(
                526945
                / max(throughput, 1e-9)
                / 3600,
                3
            )
        },
        "limitations": [
            "Prefix sampling is not representative random sampling.",
            "Memory measurements are sampled RSS.",
            "Estimate excludes candidate indexing.",
            "Estimate excludes Jaccard verification.",
            "No corpus files are modified."
        ]
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = REPORT_PATH.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temporary.replace(REPORT_PATH)

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nReport:", REPORT_PATH)


if __name__ == "__main__":
    main()