import argparse
import json
import random
import time

from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from data.simhash import (
    simhash,
    extract_words,
    build_shingles,
    hamming_distance,
    jaccard_similarity
)


INPUT_DIR = Path("datasets/audited")

REPORT_PATH = Path(
    "datasets/reports/simhash_calibration.json"
)

HAMMING_THRESHOLDS = [0, 1, 2, 3, 4, 6, 8, 12]

JACCARD_THRESHOLDS = [
    0.70, 0.75, 0.80, 0.85, 0.90, 0.95
]

MODIFICATION_RATES = [
    0.01, 0.03, 0.05, 0.10
]


def sample_documents(path, count, rng):

    reservoir = []
    eligible_seen = 0

    with path.open("r", encoding="utf-8") as file:

        for line in file:

            record = json.loads(line)

            words = extract_words(record["text"])

            if len(words) < 50:
                continue

            eligible_seen += 1

            if len(reservoir) < count:

                reservoir.append(record)

            else:

                position = rng.randrange(
                    eligible_seen
                )

                if position < count:

                    reservoir[position] = record

    return reservoir


def modify_words(words, rate, operation, rng):

    words = list(words)

    count = max(
        1,
        round(len(words) * rate)
    )

    positions = sorted(
        rng.sample(
            range(len(words)),
            min(count, len(words))
        ),
        reverse=True
    )

    for position in positions:

        if operation == "delete":

            del words[position]

        elif operation == "insert":

            words.insert(
                position,
                "nanocalibrationtoken"
            )

        elif operation == "replace":

            words[position] = (
                "nanocalibrationreplacement"
            )

        else:

            raise ValueError(
                "Unknown modification"
            )

    return " ".join(words)


def prepare_document(text):

    words = extract_words(text)

    result = simhash(
        text,
        shingle_size=3,
        minimum_words=20
    )

    shingles = build_shingles(
        words,
        shingle_size=3
    )

    return {
        "fingerprint": result.fingerprint,
        "shingles": set(shingles),
        "eligible": result.eligible
    }


def measure_pair(first, second):

    if not first["eligible"]:
        return None

    if not second["eligible"]:
        return None

    distance = hamming_distance(
        first["fingerprint"],
        second["fingerprint"]
    )

    similarity = jaccard_similarity(
        first["shingles"],
        second["shingles"]
    )

    return distance, similarity


def create_pair(
    category,
    modification,
    label,
    first,
    second
):

    result = measure_pair(
        first,
        second
    )

    if result is None:
        return None

    distance, similarity = result

    return {
        "category": category,
        "modification": modification,
        "label": label,
        "hamming": distance,
        "jaccard": similarity
    }


def generate_pairs(records, category, rng):

    pairs = []

    prepared = [
        prepare_document(record["text"])
        for record in records
    ]

    for index, record in enumerate(
        tqdm(records, desc=category)
    ):

        text = record["text"]
        words = extract_words(text)

        original = prepared[index]

        variants = [
            (
                "identical",
                text
            ),
            (
                "uppercase",
                text.upper()
            ),
            (
                "whitespace",
                text.replace(" ", "\n\t ")
            ),
            (
                "punctuation",
                " , ".join(words)
            )
        ]

        for rate in MODIFICATION_RATES:

            for operation in [
                "delete",
                "insert",
                "replace"
            ]:

                modified = modify_words(
                    words,
                    rate,
                    operation,
                    rng
                )

                variants.append((
                    f"{operation}_{rate:.2f}",
                    modified
                ))

        for modification, modified in variants:

            pair = create_pair(
                category,
                modification,
                1,
                original,
                prepare_document(modified)
            )

            if pair is not None:

                pairs.append(pair)

        # Random different-document pairs.
        # These are assumed negatives, not human-verified.

        if len(records) > 1:

            candidates = [
                i for i in range(len(records))
                if i != index
            ]

            for other in rng.sample(
                candidates,
                min(3, len(candidates))
            ):

                pair = create_pair(
                    category,
                    "random_negative",
                    0,
                    original,
                    prepared[other]
                )

                if pair is not None:

                    pairs.append(pair)

    return pairs


def calculate_metrics(
    pairs,
    maximum_hamming,
    minimum_jaccard
):

    tp = fp = tn = fn = 0

    for pair in pairs:

        predicted = (
            pair["hamming"] <= maximum_hamming
            and pair["jaccard"] >= minimum_jaccard
        )

        actual = bool(pair["label"])

        if predicted and actual:
            tp += 1

        elif predicted and not actual:
            fp += 1

        elif not predicted and actual:
            fn += 1

        else:
            tn += 1

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0.0
    )

    accuracy = (
        (tp + tn) / len(pairs)
        if pairs else 0.0
    )

    return {
        "pairs": len(pairs),
        "maximum_hamming": maximum_hamming,
        "minimum_jaccard": minimum_jaccard,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "accuracy": round(accuracy, 6)
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples",
        type=int,
        default=100
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.samples < 2:

        parser.error(
            "--samples must be at least 2"
        )

    rng = random.Random(args.seed)

    start = time.perf_counter()

    all_pairs = []

    sample_counts = {}

    files = sorted(
        INPUT_DIR.glob("*_train.jsonl")
    )

    if not files:

        raise RuntimeError(
            "Training corpus not found"
        )

    for path in files:

        category = path.stem.removesuffix(
            "_train"
        )

        print("\nSampling:", path.name)

        records = sample_documents(
            path,
            args.samples,
            rng
        )

        sample_counts[category] = len(records)

        print(
            "Selected documents:",
            len(records)
        )

        pairs = generate_pairs(
            records,
            category,
            rng
        )

        all_pairs.extend(pairs)

    print("\nEvaluating thresholds...")

    threshold_results = []

    for hamming in HAMMING_THRESHOLDS:

        for jaccard in JACCARD_THRESHOLDS:

            metrics = calculate_metrics(
                all_pairs,
                hamming,
                jaccard
            )

            threshold_results.append(metrics)

    threshold_results.sort(
        key=lambda item: (
            item["f1"],
            item["precision"],
            item["recall"]
        ),
        reverse=True
    )

    compatible_results = [
        result
        for result in threshold_results
        if result["maximum_hamming"] <= 3
    ]

    baseline = calculate_metrics(
        all_pairs,
        3,
        0.85
    )

    grouped = defaultdict(list)

    modifications = defaultdict(list)

    for pair in all_pairs:

        grouped[
            pair["category"]
        ].append(pair)

        modifications[
            pair["modification"]
        ].append(pair)

    per_category = {
        category: calculate_metrics(
            pairs,
            3,
            0.85
        )
        for category, pairs in grouped.items()
    }

    per_modification = {
        modification: calculate_metrics(
            pairs,
            3,
            0.85
        )
        for modification, pairs
        in modifications.items()
    }

    report = {
        "project": "Nano",
        "phase": "5.2.3B",
        "version": "1.0",
        "seed": args.seed,
        "samples_per_category": args.samples,
        "sample_counts": sample_counts,
        "total_documents": sum(
            sample_counts.values()
        ),
        "total_pairs": len(all_pairs),
        "positive_pairs": sum(
            pair["label"] == 1
            for pair in all_pairs
        ),
        "negative_pairs": sum(
            pair["label"] == 0
            for pair in all_pairs
        ),
        "current_configuration": baseline,
        "best_experimental_configuration":
            threshold_results[0],
        "best_four_band_configuration":
            compatible_results[0],
        "per_category": per_category,
        "per_modification": per_modification,
        "threshold_results": threshold_results,
        "elapsed_seconds": round(
            time.perf_counter() - start,
            3
        ),
        "limitations": [
            "Positive labels represent synthetic modifications.",
            "Random negatives are not human-verified.",
            "Random negatives may contain real duplicates.",
            "Semantic equivalence is not established.",
            "Programming and mathematics require separate review.",
            "Documents shorter than 50 words are excluded.",
            "Threshold selection uses the same calibration sample.",
            "Hamming thresholds above 3 require index redesign.",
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
    print("NANO SIMHASH CALIBRATION")
    print("=" * 60)

    print("Documents:", report["total_documents"])
    print("Pairs:", report["total_pairs"])

    print("\nCurrent configuration:")

    print(
        json.dumps(
            baseline,
            indent=4
        )
    )

    print("\nBest experimental configuration:")

    print(
        json.dumps(
            threshold_results[0],
            indent=4
        )
    )

    print("\nBest four-band configuration:")

    print(
        json.dumps(
            compatible_results[0],
            indent=4
        )
    )

    print("\nPer-category results:")

    for category, metrics in per_category.items():

        print(
            f"{category:20s} "
            f"Precision={metrics['precision']:.4f} "
            f"Recall={metrics['recall']:.4f} "
            f"F1={metrics['f1']:.4f}"
        )

    print("\nReport:", REPORT_PATH)


if __name__ == "__main__":
    main()