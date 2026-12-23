import argparse
import hashlib
import json
import random
import time

from pathlib import Path

from tokenizer.bpe import NanoTokenizer
from tokenizer.normalization import normalize_text


ARTIFACTS = Path("artifacts/tokenizer")
AUDITED = Path("datasets/audited")

REPORT = Path(
    "datasets/reports/tokenizer_evaluation_v2.json"
)


VALIDATION_FILES = {
    "english": "english_val.jsonl",
    "native_telugu": "native_telugu_val.jsonl",
    "programming": "programming_val.jsonl",
    "mathematics": "mathematics_val.jsonl"
}


BENCHMARK = {

    "casual_tinglish": [

        "Em sangathi?",
        "Ekkadiki vellav ninna?",
        "Ivala college undha?",
        "Nuv inka intiki raledha?",
        "Naku koncham time kavali.",
        "Antha bagane undi.",
        "Repu kaluddam sare na?",
        "Nenu tarvata cheptha.",
        "Ippude vachanu.",
        "Adhi naku teliyadhu.",
        "Em ledhu oorike adiganu.",
        "Eppatiki complete avuthundi?",
        "Intha late enduku ayyindi?",
        "Nuvvu cheppindi correct eh.",
        "Konchem sepu wait cheyyi.",
        "Ninna em chesav?",
        "Asalu vishayam enti?",
        "Nenu akkadiki vellaledu.",
        "Sarle tarvata chuddam.",
        "Idhi ela cheyyalo chepthava?",
        "Neeku emaina idea undha?",
        "Naku antha clear ga ledhu.",
        "Aithe ippudu em cheddam?",
        "Nenu kuda vasthanu.",
        "Avuna? Naku teliyaledhu.",
        "Malli okasari cheppu.",
        "Antha easy kadhu.",
        "Ivala chala pani undi.",
        "Eeroju em special?",
        "Endhuku antha kangaru?"
    ],

    "technical_tinglish": [

        "Ee function return value enti?",
        "Array lo duplicates ela remove cheyali?",
        "Python package install avvatledhu.",
        "Na laptop lo CUDA detect avvatledu.",
        "Binary search ki sorted array enduku kavali?",
        "Ee loop infinite ga run avuthundi.",
        "Git branch ela create cheyyali?",
        "Database connection fail ayyindi.",
        "Training loss taggatledhu endhuku?",
        "Learning rate ekkuva unte em avuthundi?",
        "Model parameters ela count cheyali?",
        "GPU memory usage ela check cheyali?",
        "Ee code optimize chesi ivvu.",
        "Java lo constructor enduku use chestaru?",
        "List ki tuple ki difference enti?",
        "Validation accuracy improve avvatledhu.",
        "Transformer lo attention ela work avuthundi?",
        "Dataset ni shuffle cheyyala?",
        "Tokenizer vocabulary size entha undali?",
        "Checkpoint nunchi training resume cheyacha?"
    ],

    "spelling_variants": [

        "Yenti sangathi?",
        "Entii sangathi?",
        "Epudu vasthav?",
        "Eppudu vastav?",
        "Ipudu em cheyali?",
        "Ippudu em cheyyali?",
        "Nuvu ekada unav?",
        "Nuvvu ekkada unnav?",
        "Naku ardham kaledhu.",
        "Naaku artham kaaledu.",
        "Aunu correct.",
        "Avnu correct.",
        "Avunu correct.",
        "Chala bagundi.",
        "Chaala baagundhi.",
        "Em chesthunav?",
        "Em chestunav?",
        "Em chestunnavu?",
        "Ledhu bro.",
        "Ledu bro."
    ],

    "native_mixed": [

        "Python లో list ఎలా create చేయాలి?",
        "ఈ code ఎందుకు execute అవ్వడం లేదు?",
        "Machine learning model ఎలా train చేయాలి?",
        "GPU memory ఎంత అవసరం?",
        "Database connection ఎలా establish చేయాలి?",
        "ఈ function return value ఏమిటి?",
        "Training loss ఎందుకు పెరుగుతోంది?",
        "GitHub repository ఎలా create చేయాలి?",
        "ఈ error message అర్థం ఏమిటి?",
        "Tokenizer vocabulary size ఎంత ఉండాలి?"
    ],

    "unicode_and_formatting": [

        "Hello తెలుగు 🌍",
        "Nano 😊",
        "a\tb\tc",
        "Line 1\nLine 2\n\nLine 4",
        "def hello():\n    print('Hello')",
        "x² + y² = z²",
        "₹100 + ₹200 = ₹300",
        "12345678901234567890",
        "తెలుగు English 日本語",
        "Multiple    spaces",
        "A\r\nB\r\nC",
        "Café naïve résumé",
        "👨‍💻 Python programming",
        "",
        " ",
        "\n\t"
    ]
}


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def sample_validation(path, count, seed):

    rng = random.Random(seed)

    samples = []

    seen = 0

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            record = json.loads(line)

            if record.get("split") != "val":

                raise RuntimeError(
                    f"Unexpected split in {path}"
                )

            text = record.get("text")

            if not isinstance(text, str):
                continue

            if not text.strip():
                continue

            seen += 1

            # Reservoir sampling gives every
            # document equal selection probability.

            if len(samples) < count:

                samples.append(text)

            else:

                index = rng.randrange(seen)

                if index < count:

                    samples[index] = text

    if not samples:

        raise RuntimeError(
            f"No validation samples in {path}"
        )

    return samples


def evaluate(tokenizer, samples):

    total_tokens = 0
    total_bytes = 0
    total_characters = 0

    roundtrip_failures = 0
    invalid_ids = 0

    token_counts = []

    encoding_seconds = 0.0

    # Clear the shared encoding cache so that
    # both tokenizers begin each category cold.

    tokenizer.encode_chunk.cache_clear()

    valid_ids = (
        set(tokenizer.vocab)
        | set(tokenizer.special_tokens.values())
    )

    for original in samples:

        text = normalize_text(original)

        start = time.perf_counter()

        tokens = tokenizer.encode(text)

        encoding_seconds += (
            time.perf_counter() - start
        )

        decoded = tokenizer.decode(tokens)

        if decoded != text:

            roundtrip_failures += 1

        invalid_ids += sum(
            token not in valid_ids
            for token in tokens
        )

        total_tokens += len(tokens)

        total_bytes += len(
            text.encode("utf-8")
        )

        total_characters += len(text)

        token_counts.append(len(tokens))

    sorted_counts = sorted(token_counts)

    p95_index = min(
        len(sorted_counts) - 1,
        int(0.95 * (len(sorted_counts) - 1))
    )

    return {

        "documents": len(samples),

        "total_tokens": total_tokens,

        "total_bytes": total_bytes,

        "total_characters": total_characters,

        "bytes_per_token": round(
            total_bytes / max(total_tokens, 1),
            4
        ),

        "characters_per_token": round(
            total_characters / max(total_tokens, 1),
            4
        ),

        "average_tokens_per_document": round(
            total_tokens / len(samples),
            4
        ),

        "p95_tokens_per_document":
            sorted_counts[p95_index],

        "encoding_seconds": round(
            encoding_seconds,
            6
        ),

        "tokens_per_second": round(
            total_tokens
            / max(encoding_seconds, 1e-9),
            2
        ),

        "roundtrip_failures": roundtrip_failures,

        "roundtrip_accuracy": round(
            (
                1 - roundtrip_failures / len(samples)
            ) * 100,
            4
        ),

        "invalid_token_ids": invalid_ids
    }


def check_special_tokens(tokenizer):

    expected = {

        "<|pad|>": 256,
        "<|bos|>": 257,
        "<|eos|>": 258,
        "<|system|>": 259,
        "<|user|>": 260,
        "<|assistant|>": 261,
        "<|end|>": 262
    }

    if tokenizer.special_tokens != expected:

        return False

    ids = tokenizer.encode(
        "Nano",
        add_bos=True,
        add_eos=True
    )

    if ids[0] != expected["<|bos|>"]:

        return False

    if ids[-1] != expected["<|eos|>"]:

        return False

    if tokenizer.decode(ids) != "Nano":

        return False

    # Literal special-token strings in user text
    # must not become actual control tokens.

    special_ids = set(expected.values())

    for literal in expected:

        encoded = tokenizer.encode(literal)

        if special_ids.intersection(encoded):

            return False

        if tokenizer.decode(encoded) != literal:

            return False

    return True


def compare(v1, v2):

    a = v1["total_tokens"]
    b = v2["total_tokens"]

    return round(
        (a - b) / max(a, 1) * 100,
        4
    )


def run(sample_count=300, seed=42):

    v1_path = ARTIFACTS / "tokenizer_v1.json"
    v2_path = ARTIFACTS / "tokenizer_v2.json"

    print("Loading tokenizers...")

    v1 = NanoTokenizer.load(v1_path)
    v2 = NanoTokenizer.load(v2_path)

    categories = dict(BENCHMARK)

    print("Sampling validation corpus...")

    for category, filename in VALIDATION_FILES.items():

        categories[category] = sample_validation(
            AUDITED / filename,
            sample_count,
            seed
        )

    results = {}

    print("\n" + "=" * 80)
    print("NANO MULTILINGUAL TOKENIZER EVALUATION")
    print("=" * 80)

    print(
        f"{'Category':26}"
        f"{'V1 Tokens':>12}"
        f"{'V2 Tokens':>12}"
        f"{'Reduction':>14}"
    )

    print("-" * 64)

    for category, samples in categories.items():

        first = evaluate(v1, samples)
        second = evaluate(v2, samples)

        reduction = compare(first, second)

        results[category] = {

            "v1": first,

            "v2": second,

            "token_reduction_percent":
                reduction
        }

        print(
            f"{category:26}"
            f"{first['total_tokens']:12,d}"
            f"{second['total_tokens']:12,d}"
            f"{reduction:13.2f}%"
        )

    tinglish_categories = [

        "casual_tinglish",
        "technical_tinglish",
        "spelling_variants"
    ]

    tinglish_v1 = sum(
        results[name]["v1"]["total_tokens"]
        for name in tinglish_categories
    )

    tinglish_v2 = sum(
        results[name]["v2"]["total_tokens"]
        for name in tinglish_categories
    )

    tinglish_reduction = round(
        (tinglish_v1 - tinglish_v2)
        / max(tinglish_v1, 1)
        * 100,
        4
    )

    checks = {

        "vocabulary_size":
            v2.vocab_size == 32768,

        "special_token_compatibility":
            check_special_tokens(v2),

        "all_roundtrips":
            all(
                item["v2"]["roundtrip_failures"] == 0
                for item in results.values()
            ),

        "all_token_ids_valid":
            all(
                item["v2"]["invalid_token_ids"] == 0
                for item in results.values()
            ),

        "tinglish_reduction_at_least_15_percent":
            tinglish_reduction >= 15,

        "english_degradation_at_most_5_percent":
            results["english"][
                "token_reduction_percent"
            ] >= -5,

        "telugu_degradation_at_most_5_percent":
            results["native_telugu"][
                "token_reduction_percent"
            ] >= -5,

        "programming_degradation_at_most_5_percent":
            results["programming"][
                "token_reduction_percent"
            ] >= -5,

        "mathematics_degradation_at_most_5_percent":
            results["mathematics"][
                "token_reduction_percent"
            ] >= -5
    }

    report = {

        "seed": seed,

        "validation_samples_per_category":
            sample_count,

        "v1": {

            "path": str(v1_path),

            "sha256": sha256_file(v1_path),

            "vocabulary_size": v1.vocab_size
        },

        "v2": {

            "path": str(v2_path),

            "sha256": sha256_file(v2_path),

            "vocabulary_size": v2.vocab_size
        },

        "total_evaluation_documents": sum(
            len(samples)
            for samples in categories.values()
        ),

        "tinglish_summary": {

            "v1_tokens": tinglish_v1,

            "v2_tokens": tinglish_v2,

            "reduction_percent":
                tinglish_reduction
        },

        "categories": results,

        "acceptance_checks": checks,

        "all_checks_passed":
            all(checks.values()),

        "recommendation": (
            "V2 candidate accepted"
            if all(checks.values())
            else "Review trade-offs before selection"
        ),

        "limitations": [

            "Tinglish benchmark is newly authored, not verified human conversation data",

            "Benchmark phrases may overlap naturally with training documents",

            "Corpus validation is exact-deduplicated but not fully semantic-deduplicated",

            "Encoding timings are single-run measurements",

            "Tokenizer efficiency does not measure language understanding"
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

    print("\n" + "=" * 64)
    print("TINGLISH SUMMARY")
    print("=" * 64)

    print("V1 tokens:", tinglish_v1)
    print("V2 tokens:", tinglish_v2)

    print(
        "Reduction:",
        f"{tinglish_reduction:.2f}%"
    )

    print("\nACCEPTANCE CHECKS")

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    print(
        "\nRecommendation:",
        report["recommendation"]
    )

    print("Report saved:", REPORT)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples",
        type=int,
        default=300
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.samples <= 0:

        parser.error(
            "--samples must be positive"
        )

    run(
        sample_count=args.samples,
        seed=args.seed
    )