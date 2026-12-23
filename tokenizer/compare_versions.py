import json
from pathlib import Path

from tokenizer.bpe import NanoTokenizer

from tokenizer.evaluate_multilingual import (
    BENCHMARK,
    VALIDATION_FILES,
    sample_validation,
    evaluate,
    check_special_tokens,
    sha256_file
)


ARTIFACTS = Path("artifacts/tokenizer")
AUDITED = Path("datasets/audited")

REPORT = Path(
    "datasets/reports/tokenizer_comparison.json"
)

VERSIONS = {
    "v1": 32768,
    "v2": 32768,
    "v3": 40960
}


def reduction(baseline, candidate):

    return round(
        (baseline - candidate)
        / max(baseline, 1) * 100,
        4
    )


def run():

    categories = dict(BENCHMARK)

    for category, filename in VALIDATION_FILES.items():

        categories[category] = sample_validation(
            AUDITED / filename,
            count=10000,
            seed=42
        )

    results = {}

    for version, expected_vocab in VERSIONS.items():

        path = ARTIFACTS / f"tokenizer_{version}.json"

        tokenizer = NanoTokenizer.load(path)

        print(f"\nEvaluating {version.upper()}...")

        results[version] = {
            "vocabulary": tokenizer.vocab_size,
            "expected_vocabulary": expected_vocab,
            "sha256": sha256_file(path),
            "special_tokens_valid": check_special_tokens(
                tokenizer
            ),
            "categories": {}
        }

        for category, samples in categories.items():

            metrics = evaluate(
                tokenizer,
                samples
            )

            results[version]["categories"][
                category
            ] = metrics

            print(
                f"{category:26}"
                f"{metrics['total_tokens']:12,d}"
            )

        tokenizer.encode_chunk.cache_clear()

        del tokenizer

    print("\n" + "=" * 85)
    print("NANO TOKENIZER COMPARISON")
    print("=" * 85)

    print(
        f"{'Category':26}"
        f"{'V1':>12}"
        f"{'V2':>12}"
        f"{'V3':>12}"
        f"{'V3 vs V1':>14}"
    )

    for category in categories:

        counts = [
            results[v]["categories"][category][
                "total_tokens"
            ]
            for v in VERSIONS
        ]

        print(
            f"{category:26}"
            f"{counts[0]:12,d}"
            f"{counts[1]:12,d}"
            f"{counts[2]:12,d}"
            f"{reduction(counts[0], counts[2]):13.2f}%"
        )

    tinglish_categories = [
        "casual_tinglish",
        "technical_tinglish",
        "spelling_variants"
    ]

    summaries = {}

    for version in VERSIONS:

        summaries[version] = sum(
            results[version]["categories"][name][
                "total_tokens"
            ]
            for name in tinglish_categories
        )

    print("\nTINGLISH SUMMARY")

    for version, count in summaries.items():

        print(
            f"{version.upper()}: "
            f"{count} tokens | "
            f"{reduction(summaries['v1'], count):.2f}% "
            "reduction"
        )

    checks = {}

    for version in ("v2", "v3"):

        candidate = results[version]

        checks[version] = {

            "vocabulary_valid":
                candidate["vocabulary"]
                == candidate["expected_vocabulary"],

            "special_tokens_valid":
                candidate["special_tokens_valid"],

            "roundtrips_valid":
                all(
                    metrics["roundtrip_failures"] == 0
                    for metrics in
                    candidate["categories"].values()
                ),

            "token_ids_valid":
                all(
                    metrics["invalid_token_ids"] == 0
                    for metrics in
                    candidate["categories"].values()
                ),

            "tinglish_improvement":
                reduction(
                    summaries["v1"],
                    summaries[version]
                ) >= 15
        }

        for category in VALIDATION_FILES:

            baseline = results["v1"]["categories"][
                category
            ]["total_tokens"]

            current = candidate["categories"][
                category
            ]["total_tokens"]

            checks[version][
                f"{category}_efficiency"
            ] = reduction(
                baseline,
                current
            ) >= -5

    for version, version_checks in checks.items():

        print(f"\n{version.upper()} ACCEPTANCE CHECKS")

        for name, passed in version_checks.items():

            status = "PASS" if passed else "FAIL"

            print(f"[{status}] {name}")

    report = {
        "versions": results,
        "tinglish_tokens": summaries,
        "acceptance_checks": checks,
        "accepted_candidates": [
            version
            for version, version_checks in checks.items()
            if all(version_checks.values())
        ]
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

    print("\nAccepted candidates:")
    print(report["accepted_candidates"])

    print("\nReport saved:", REPORT)


if __name__ == "__main__":
    run()