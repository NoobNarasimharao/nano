import argparse
import json
import random
import time

from pathlib import Path
from collections import Counter, defaultdict

import psutil

from tqdm import tqdm

from data.simhash import (
    simhash,
    extract_words,
    build_shingles,
    hamming_distance,
    jaccard_similarity
)

from data.minhash import (
    minhash,
    band_keys,
    estimate_jaccard
)

from data.calibrate_simhash import (
    sample_documents,
    modify_words
)


INPUT_DIR = Path("datasets/audited")

REPORT_PATH = Path(
    "datasets/reports/minhash_benchmark.json"
)

BAND_CONFIGURATIONS = [8, 16, 32]

JACCARD_THRESHOLDS = [0.70, 0.85]

MODIFICATION_RATES = [
    0.01, 0.03, 0.05, 0.10
]


def prepare(text):

    words = extract_words(text)

    shingles = set(
        build_shingles(words, 3)
    )

    sim = simhash(text)

    mini = minhash(text)

    if not sim.eligible or not mini.eligible:
        return None

    keys = {
        bands: band_keys(
            mini.signature,
            bands
        )
        for bands in BAND_CONFIGURATIONS
    }

    return {
        "simhash": sim.fingerprint,
        "minhash": mini.signature,
        "shingles": shingles,
        "bands": keys
    }


def compare(first, second, label, category, kind):

    if first is None or second is None:
        return None

    distance = hamming_distance(
        first["simhash"],
        second["simhash"]
    )

    exact = jaccard_similarity(
        first["shingles"],
        second["shingles"]
    )

    estimated = estimate_jaccard(
        first["minhash"],
        second["minhash"]
    )

    candidates = {}

    for bands in BAND_CONFIGURATIONS:

        candidates[bands] = any(
            a == b
            for a, b in zip(
                first["bands"][bands],
                second["bands"][bands]
            )
        )

    return {
        "category": category,
        "kind": kind,
        "label": label,
        "hamming": distance,
        "jaccard": exact,
        "estimated_jaccard": estimated,
        "minhash_candidates": candidates
    }


def evaluate(pairs, method, bands, threshold):

    counts = Counter()

    for pair in pairs:

        sim_candidate = (
            pair["hamming"] <= 3
        )

        min_candidate = (
            pair["minhash_candidates"][bands]
        )

        if method == "simhash":

            candidate = sim_candidate

        elif method == "minhash":

            candidate = min_candidate

        elif method == "hybrid":

            candidate = (
                sim_candidate or min_candidate
            )

        else:

            raise ValueError(
                "Unknown retrieval method"
            )

        lexical_positive = (
            pair["jaccard"] >= threshold
        )

        predicted = (
            candidate and lexical_positive
        )

        counts["pairs"] += 1

        counts["candidates"] += int(
            candidate
        )

        counts["lexical_positives"] += int(
            lexical_positive
        )

        counts["retrieved_lexical_positives"] += int(
            candidate and lexical_positive
        )

        if predicted and pair["label"]:
            counts["tp"] += 1

        elif predicted and not pair["label"]:
            counts["fp"] += 1

        elif not predicted and pair["label"]:
            counts["fn"] += 1

        else:
            counts["tn"] += 1

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]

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

    lexical_recall = (
        counts["retrieved_lexical_positives"]
        / counts["lexical_positives"]
        if counts["lexical_positives"]
        else 0.0
    )

    return {
        "method": method,
        "bands": bands,
        "jaccard_threshold": threshold,
        "pairs": counts["pairs"],
        "candidates": counts["candidates"],
        "lexical_positives":
            counts["lexical_positives"],
        "retrieved_lexical_positives":
            counts["retrieved_lexical_positives"],
        "candidate_recall": round(
            lexical_recall, 6
        ),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": counts["tn"]
    }


def generate_pairs(records, category, rng):

    pairs = []

    originals = [
        prepare(record["text"])
        for record in records
    ]

    for i, record in enumerate(
        tqdm(records, desc=category)
    ):

        text = record["text"]
        words = extract_words(text)

        variants = [
            ("identical", text),
            ("uppercase", text.upper()),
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
                "insert",
                "delete",
                "replace"
            ]:

                variants.append((
                    f"{operation}_{rate}",
                    modify_words(
                        words,
                        rate,
                        operation,
                        rng
                    )
                ))

        for kind, modified in variants:

            pair = compare(
                originals[i],
                prepare(modified),
                1,
                category,
                kind
            )

            if pair is not None:
                pairs.append(pair)

        other_indices = [
            j for j in range(len(records))
            if j != i
        ]

        for j in rng.sample(
            other_indices,
            min(3, len(other_indices))
        ):

            pair = compare(
                originals[i],
                originals[j],
                0,
                category,
                "random_negative"
            )

            if pair is not None:
                pairs.append(pair)

    return pairs


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples",
        type=int,
        default=30
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=43
    )

    args = parser.parse_args()

    if args.samples < 2:
        parser.error(
            "Samples must be at least 2"
        )

    rng = random.Random(args.seed)

    process = psutil.Process()

    peak_ram = process.memory_info().rss

    start = time.perf_counter()

    files = sorted(
        INPUT_DIR.glob("*_train.jsonl")
    )

    if not files:
        raise RuntimeError(
            "Training corpus not found"
        )

    pairs = []

    sample_counts = {}

    for path in files:

        category = path.stem.removesuffix(
            "_train"
        )

        print("\nSampling:", category)

        records = sample_documents(
            path,
            args.samples,
            rng
        )

        sample_counts[category] = len(
            records
        )

        pairs.extend(
            generate_pairs(
                records,
                category,
                rng
            )
        )

        peak_ram = max(
            peak_ram,
            process.memory_info().rss
        )

    results = []

    for threshold in JACCARD_THRESHOLDS:

        results.append(
            evaluate(
                pairs,
                "simhash",
                32,
                threshold
            )
        )

        for bands in BAND_CONFIGURATIONS:

            for method in [
                "minhash",
                "hybrid"
            ]:

                results.append(
                    evaluate(
                        pairs,
                        method,
                        bands,
                        threshold
                    )
                )

    absolute_errors = [
        abs(
            pair["estimated_jaccard"]
            - pair["jaccard"]
        )
        for pair in pairs
    ]

    categories = defaultdict(list)

    for pair in pairs:

        categories[
            pair["category"]
        ].append(pair)

    per_category = {}

    for category, group in categories.items():

        per_category[category] = [
            evaluate(
                group,
                "hybrid",
                32,
                threshold
            )
            for threshold in JACCARD_THRESHOLDS
        ]

    report = {
        "project": "Nano",
        "phase": "5.2.3B.1",
        "version": "1.0",
        "sampling_seed": args.seed,
        "minhash_seed": 42,
        "signature_size": 128,
        "samples_per_category": args.samples,
        "sample_counts": sample_counts,
        "total_documents": sum(
            sample_counts.values()
        ),
        "total_pairs": len(pairs),
        "band_configurations":
            BAND_CONFIGURATIONS,
        "mean_absolute_jaccard_error": (
            sum(absolute_errors)
            / max(len(absolute_errors), 1)
        ),
        "results": results,
        "per_category": per_category,
        "elapsed_seconds": round(
            time.perf_counter() - start,
            3
        ),
        "sampled_peak_ram_mib": round(
            peak_ram / 1024**2,
            2
        ),
        "limitations": [
            "Synthetic positives are not semantic labels.",
            "Random negatives are not human-verified.",
            "Different sampling seed does not guarantee disjoint samples.",
            "Candidate recall is measured on sampled pairs.",
            "Corpus-wide candidate volume is not measured.",
            "No SQLite MinHash index is built.",
            "RAM measurements are sampled between categories.",
            "No corpus files are modified."
        ]
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = REPORT_PATH.with_suffix(
        ".tmp"
    )

    temporary.write_text(
        json.dumps(
            report,
            indent=4
        ),
        encoding="utf-8"
    )

    temporary.replace(REPORT_PATH)

    print("\n" + "=" * 65)
    print("NANO HYBRID MINHASH BENCHMARK")
    print("=" * 65)

    print(
        "Documents:",
        report["total_documents"]
    )

    print(
        "Pairs:",
        report["total_pairs"]
    )

    print(
        "MinHash Jaccard MAE:",
        round(
            report["mean_absolute_jaccard_error"],
            6
        )
    )

    print()

    for result in results:

        print(
            f"{result['method']:8s} "
            f"Bands={result['bands']:2d} "
            f"J={result['jaccard_threshold']:.2f} "
            f"CandidateRecall="
            f"{result['candidate_recall']:.4f} "
            f"Recall={result['recall']:.4f} "
            f"F1={result['f1']:.4f} "
            f"Candidates={result['candidates']}"
        )

    print(
        "\nElapsed:",
        report["elapsed_seconds"],
        "seconds"
    )

    print(
        "Sampled RAM:",
        report["sampled_peak_ram_mib"],
        "MiB"
    )

    print("\nReport:", REPORT_PATH)


if __name__ == "__main__":
    main()