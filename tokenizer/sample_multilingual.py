import argparse
import hashlib
import json
import random

from pathlib import Path
from collections import defaultdict

from tqdm import tqdm


MIB = 1024 ** 2

AUDITED = Path("datasets/audited")

AUDIT_REPORT = Path(
    "datasets/reports/corpus_audit.json"
)

OUTPUT = Path(
    "datasets/processed/tokenizer_corpus_v2.txt"
)

REPORT = Path(
    "datasets/reports/tokenizer_sampling_v2.json"
)


# Separate allocations for each original source.

ALLOCATIONS = [

    (
        "english_train.jsonl",
        "english",
        15
    ),

    (
        "native_telugu_train.jsonl",
        "telugu",
        6
    ),

    (
        "native_telugu_train.jsonl",
        "telugu_indiccorp",
        4
    ),

    (
        "tinglish_train.jsonl",
        "synthetic_tinglish",
        3
    ),

    (
        "tinglish_train.jsonl",
        "indictalk_romanized",
        7
    ),

    (
        "native_mixed_train.jsonl",
        "indictalk_native_mixed",
        5
    ),

    (
        "programming_train.jsonl",
        "programming",
        5
    ),

    (
        "mathematics_train.jsonl",
        "mathematics",
        5
    )
]


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            chunk = file.read(MIB)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def verify_audit():

    with AUDIT_REPORT.open(
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    if report.get("test_mode"):

        raise RuntimeError(
            "Production audit required"
        )

    if report["totals"].get(
        "cross_split_duplicates", 0
    ) != 0:

        raise RuntimeError(
            "Cross-split duplicates detected"
        )

    print("Verifying audited files...")

    for name in sorted({
        item[0] for item in ALLOCATIONS
    }):

        path = AUDITED / name

        if not path.exists():

            raise FileNotFoundError(path)

        expected = report[
            "manifest"
        ][name]["sha256"]

        actual = sha256_file(path)

        if actual != expected:

            raise RuntimeError(
                f"SHA-256 mismatch: {name}"
            )

        print("Verified:", name)

    return report


def build_index(path, allowed_sources):

    index = defaultdict(list)

    with path.open("rb") as file:

        progress = tqdm(
            total=path.stat().st_size,
            desc=f"Indexing {path.name}",
            unit="B",
            unit_scale=True
        )

        while True:

            offset = file.tell()

            line = file.readline()

            if not line:
                break

            progress.update(len(line))

            record = json.loads(line)

            if record.get("split") != "train":

                raise RuntimeError(
                    f"Non-training document in {path}"
                )

            source = record.get("source")

            if source not in allowed_sources:
                continue

            text = record.get("text")

            if not isinstance(text, str):
                continue

            if not text.strip():
                continue

            size = len(
                text.encode("utf-8")
            ) + 2

            index[source].append(
                (offset, size)
            )

        progress.close()

    return index


def select_documents(
    entries,
    target_bytes,
    rng
):

    entries = list(entries)

    rng.shuffle(entries)

    selected = []

    written = 0

    for offset, size in entries:

        remaining = (
            target_bytes - written
        )

        if size > remaining:
            continue

        selected.append(
            (offset, size)
        )

        written += size

        if written >= target_bytes:
            break

    return selected, written


def build(seed=42):

    if OUTPUT.exists():

        raise FileExistsError(
            f"{OUTPUT} already exists. "
            "Back it up before rebuilding."
        )

    audit = verify_audit()

    rng = random.Random(seed)

    grouped = defaultdict(list)

    for filename, source, target_mib in ALLOCATIONS:

        grouped[filename].append(
            (source, target_mib)
        )

    selected_documents = []

    statistics = {}

    for filename, allocations in grouped.items():

        path = AUDITED / filename

        allowed_sources = {
            source
            for source, _ in allocations
        }

        index = build_index(
            path,
            allowed_sources
        )

        for source, target_mib in allocations:

            target_bytes = int(
                target_mib * MIB
            )

            entries = index.get(
                source, []
            )

            if not entries:

                raise RuntimeError(
                    f"No documents for {source}"
                )

            selected, selected_bytes = (
                select_documents(
                    entries,
                    target_bytes,
                    rng
                )
            )

            coverage = (
                selected_bytes
                / target_bytes
            )

            if coverage < 0.99:

                raise RuntimeError(
                    f"Insufficient sample for {source}: "
                    f"{coverage:.2%}"
                )

            for offset, size in selected:

                selected_documents.append(
                    (
                        filename,
                        offset,
                        size,
                        source
                    )
                )

            statistics[source] = {

                "available_documents": len(
                    entries
                ),

                "selected_documents": len(
                    selected
                ),

                "target_mib": target_mib,

                "selected_mib": round(
                    selected_bytes / MIB,
                    4
                ),

                "coverage_percent": round(
                    coverage * 100,
                    4
                )
            }

            print(
                f"{source}: "
                f"{len(selected)} documents, "
                f"{selected_bytes / MIB:.4f} MiB"
            )

        del index

    # Shuffle documents across all sources.

    rng.shuffle(
        selected_documents
    )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = OUTPUT.with_suffix(
        ".partial"
    )

    files = {}

    written_bytes = 0

    try:

        for filename in grouped:

            files[filename] = (
                AUDITED / filename
            ).open("rb")

        with temporary.open("wb") as output:

            for (
                filename,
                offset,
                expected_size,
                source

            ) in tqdm(
                selected_documents,
                desc="Writing multilingual sample",
                unit="doc"
            ):

                file = files[filename]

                file.seek(offset)

                record = json.loads(
                    file.readline()
                )

                if record["split"] != "train":

                    raise RuntimeError(
                        "Validation leakage detected"
                    )

                if record["source"] != source:

                    raise RuntimeError(
                        "Source mismatch"
                    )

                data = (
                    record["text"] + "\n\n"
                ).encode("utf-8")

                if len(data) != expected_size:

                    raise RuntimeError(
                        "Document size mismatch"
                    )

                output.write(data)

                written_bytes += len(data)

    finally:

        for file in files.values():

            file.close()

    temporary.replace(OUTPUT)

    if OUTPUT.stat().st_size != written_bytes:

        raise RuntimeError(
            "Output size mismatch"
        )

    report = {

        "version": "2.0",

        "seed": seed,

        "sampling_method":
            "deterministic_random_document_sampling",

        "train_only": True,

        "target_mib": sum(
            item[2]
            for item in ALLOCATIONS
        ),

        "actual_mib": round(
            written_bytes / MIB,
            4
        ),

        "selected_documents": len(
            selected_documents
        ),

        "sha256": sha256_file(
            OUTPUT
        ),

        "audit_quality_version": audit[
            "quality_version"
        ],

        "sources": statistics,

        "output": str(OUTPUT)
    }

    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT.write_text(

        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("NANO TOKENIZER V2 CORPUS READY")
    print("=" * 60)

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        )
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    build(seed=args.seed)