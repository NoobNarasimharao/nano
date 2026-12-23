import argparse
import hashlib
import json
import random
import re
import unicodedata

from collections import Counter
from pathlib import Path

from data.tinglish_seeds import SEEDS
from data.tinglish_seeds import MULTI_TURN_SEEDS


OUTPUT_DIR = Path(
    "datasets/instruction/tinglish"
)


VARIATIONS = {
    "enti": ["yenti", "entii"],
    "eppudu": ["epudu"],
    "ippudu": ["ipudu"],
    "nuvvu": ["nuvu", "nuv"],
    "unnav": ["unav", "unnavu"],
    "ledu": ["ledhu"],
    "kaledu": ["kaledhu"],
    "cheppu": ["chepu"],
    "chey": ["chai", "cheyyi"],
    "naku": ["naaku"],
    "chala": ["chaala"],
    "avunu": ["aunu", "avnu"],
    "ardham": ["artham"],
    "chestunnav": ["chestunav", "chesthunav"],
    "vastundi": ["vasthundi"],
    "konchem": ["koncham"],
    "enduku": ["endhuku"],
    "ivvu": ["ivu"],
    "matladu": ["maatlaadu"],
    "bagunnanu": ["baagunnanu"]
}


PREFIXES = [
    "Bro",
    "Nano",
    "Hey",
    "Oka doubt",
    "Please"
]


SUFFIXES = [
    "bro",
    "please",
    "Nano"
]


RESERVED_TOKENS = {
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>"
}


def normalize(text):

    return unicodedata.normalize(
        "NFC", text
    ).strip()


def hash_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def canonical_messages(messages):

    return json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":")
    )


def validate_messages(messages):

    if not isinstance(messages, list):
        return False

    if len(messages) < 2:
        return False

    if len(messages) % 2 != 0:
        return False

    for index, message in enumerate(messages):

        expected_role = (
            "user"
            if index % 2 == 0
            else "assistant"
        )

        if message.get("role") != expected_role:
            return False

        content = message.get("content")

        if not isinstance(content, str):
            return False

        if not content.strip():
            return False

        if len(content) > 20000:
            return False

        if any(
            token in content
            for token in RESERVED_TOKENS
        ):
            return False

    return True


def make_messages(question, answer):

    return [
        {
            "role": "user",
            "content": normalize(question)
        },
        {
            "role": "assistant",
            "content": normalize(answer)
        }
    ]


def make_record(
    messages,
    category,
    group_id=None,
    synthetic=False,
    source="nano_curated",
    augmentation="none"
):

    if not validate_messages(messages):

        raise ValueError(
            "Invalid conversation"
        )

    digest = hash_text(
        canonical_messages(messages)
    )

    return {
        "id": digest,
        "group_id": group_id or digest,
        "language": "te-Latn",
        "category": category,
        "source": source,
        "synthetic": synthetic,
        "augmentation": augmentation,
        "messages": messages
    }


def spelling_variation(
    text,
    rng,
    probability=0.35
):

    def replace(match):

        word = match.group()

        variants = VARIATIONS.get(
            word.lower()
        )

        if (
            variants
            and rng.random() < probability
        ):

            replacement = rng.choice(
                variants
            )

            if word.isupper():
                return replacement.upper()

            if word[0].isupper():
                return replacement.capitalize()

            return replacement

        return word

    return re.sub(
        r"\b[A-Za-z]+\b",
        replace,
        text
    )


def augment_question(question, rng):

    result = spelling_variation(
        question,
        rng
    )

    if rng.random() < 0.25:

        result = (
            rng.choice(PREFIXES)
            + ", "
            + result
        )

    if rng.random() < 0.20:

        result = (
            result.rstrip("?!.")
            + " "
            + rng.choice(SUFFIXES)
        )

    if rng.random() < 0.15:

        result = result.lower()

    return normalize(result)


def generate_curated(rng, variants):

    for category, examples in SEEDS.items():

        for question, answer in examples:

            original = make_record(
                make_messages(question, answer),
                category
            )

            yield original

            # Avoid altering language directives,
            # literal code and exact translations.

            if category == "language_switching":
                continue

            seen = {question}

            for _ in range(variants * 5):

                if len(seen) >= variants + 1:
                    break

                augmented = augment_question(
                    question,
                    rng
                )

                if augmented in seen:
                    continue

                seen.add(augmented)

                yield make_record(
                    make_messages(
                        augmented,
                        answer
                    ),
                    category,
                    group_id=original["group_id"],
                    synthetic=True,
                    augmentation="spelling_style"
                )


def generate_multi_turn(rng, variants):

    for conversation in MULTI_TURN_SEEDS:

        messages = [
            {
                "role": role,
                "content": normalize(content)
            }
            for role, content in conversation
        ]

        original = make_record(
            messages,
            "multi_turn"
        )

        yield original

        seen = {
            canonical_messages(messages)
        }

        for _ in range(variants * 5):

            if len(seen) >= variants + 1:
                break

            augmented = []

            for message in messages:

                content = message["content"]

                if message["role"] == "user":

                    content = spelling_variation(
                        content,
                        rng
                    )

                augmented.append({
                    "role": message["role"],
                    "content": content
                })

            key = canonical_messages(
                augmented
            )

            if key in seen:
                continue

            seen.add(key)

            yield make_record(
                augmented,
                "multi_turn",
                group_id=original["group_id"],
                synthetic=True,
                augmentation="spelling"
            )


def generate_math(rng, count):

    seen_problems = set()

    operations = [
        "addition",
        "subtraction",
        "multiplication",
        "division",
        "percentage",
        "square",
        "even_sum",
        "arithmetic_series"
    ]

    generated = 0

    while generated < count:

        operation = operations[
            generated % len(operations)
        ]

        a = rng.randint(2, 500)
        b = rng.randint(2, 100)

        if operation == "addition":

            a, b = sorted((a, b))

            question = f"{a} + {b} entha?"

            result = a + b

            answer = f"{a} + {b} = {result}."

        elif operation == "subtraction":

            a, b = max(a, b), min(a, b)

            question = f"{a} lo {b} subtract chesthe entha?"

            result = a - b

            answer = f"{a} - {b} = {result}."

        elif operation == "multiplication":

            a, b = sorted((a, b))

            question = f"{a} ni {b} tho multiply chey"

            result = a * b

            answer = f"{a} × {b} = {result}."

        elif operation == "division":

            dividend = a * b

            question = f"{dividend} ni {b} tho divide chey"

            result = a

            answer = f"{dividend} ÷ {b} = {result}."

        elif operation == "percentage":

            percentage = rng.choice(
                [5, 10, 15, 20, 25, 30, 40, 50, 75]
            )

            a = a * 100

            result = (
                a * percentage // 100
            )

            question = f"{a} lo {percentage}% entha?"

            answer = (
                f"{a} × {percentage} / 100"
                f" = {result}."
            )

        elif operation == "square":

            result = a * a

            question = f"{a} square entha?"

            answer = f"{a} × {a} = {result}."

        elif operation == "even_sum":

            n = a
            k = n // 2

            result = k * (k + 1)

            question = (
                f"1 nunchi {n} varaku "
                f"even numbers sum entha?"
            )

            answer = (
                f"Even numbers count = {k}. "
                f"Sum formula k(k + 1). "
                f"{k} × {k + 1} = {result}."
            )

        else:

            n = a

            result = n * (n + 1) // 2

            question = (
                f"1 nunchi {n} varaku "
                f"natural numbers sum entha?"
            )

            answer = (
                f"Formula n(n + 1)/2. "
                f"{n} × {n + 1} / 2 = {result}."
            )

        if question in seen_problems:
            continue

        seen_problems.add(question)

        record = make_record(
            make_messages(question, answer),
            "mathematics",
            synthetic=True,
            source="nano_math_generator",
            augmentation="programmatic"
        )

        record["expected_answer"] = str(result)

        yield record

        generated += 1


def assign_split(
    group_id,
    validation_ratio=0.05
):

    value = int(
        hash_text(group_id)[:16],
        16
    ) / (16 ** 16)

    return (
        "val"
        if value < validation_ratio
        else "train"
    )


def build(
    variants,
    math_count,
    seed,
    validation_ratio
):

    rng = random.Random(seed)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_path = OUTPUT_DIR / "train.jsonl"
    val_path = OUTPUT_DIR / "val.jsonl"

    if train_path.exists() or val_path.exists():

        raise FileExistsError(
            "Output already exists. "
            "Back up the existing dataset "
            "before rebuilding."
        )

    records = []

    records.extend(
        generate_curated(
            rng,
            variants
        )
    )

    records.extend(
        generate_multi_turn(
            rng,
            variants
        )
    )

    records.extend(
        generate_math(
            rng,
            math_count
        )
    )

    rng.shuffle(records)

    seen = set()

    groups = {
        "train": set(),
        "val": set()
    }

    split_counts = Counter()
    category_counts = Counter()
    source_counts = Counter()

    duplicates = 0
    rejected = 0

    train_temp = train_path.with_suffix(
        ".partial"
    )

    val_temp = val_path.with_suffix(
        ".partial"
    )

    with (
        train_temp.open(
            "w",
            encoding="utf-8",
            newline="\n"
        ) as train_file,

        val_temp.open(
            "w",
            encoding="utf-8",
            newline="\n"
        ) as val_file
    ):

        files = {
            "train": train_file,
            "val": val_file
        }

        for record in records:

            if not validate_messages(
                record["messages"]
            ):

                rejected += 1
                continue

            if record["id"] in seen:

                duplicates += 1
                continue

            seen.add(record["id"])

            split = assign_split(
                record["group_id"],
                validation_ratio
            )

            record["split"] = split

            groups[split].add(
                record["group_id"]
            )

            files[split].write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

            split_counts[split] += 1

            category_counts[
                record["category"]
            ] += 1

            source_counts[
                record["source"]
            ] += 1

    overlap = (
        groups["train"]
        & groups["val"]
    )

    if overlap:

        raise RuntimeError(
            "Group leakage detected"
        )

    if not split_counts["train"]:

        raise RuntimeError(
            "Training split is empty"
        )

    if not split_counts["val"]:

        raise RuntimeError(
            "Validation split is empty"
        )

    train_temp.replace(train_path)
    val_temp.replace(val_path)

    report = {
        "seed": seed,
        "generated": len(records),
        "accepted": len(seen),
        "duplicates": duplicates,
        "rejected": rejected,
        "splits": dict(split_counts),
        "categories": dict(category_counts),
        "sources": dict(source_counts),
        "unique_groups": (
            len(groups["train"])
            + len(groups["val"])
        ),
        "group_overlap": len(overlap),
        "validation_ratio_target": validation_ratio,
        "train_file_mib": round(
            train_path.stat().st_size / 1024**2,
            3
        ),
        "val_file_mib": round(
            val_path.stat().st_size / 1024**2,
            3
        )
    }

    report_path = Path(
        "datasets/reports/tinglish_instructions.json"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("=" * 60)
    print("NANO TINGLISH INSTRUCTION DATASET")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--variants",
        type=int,
        default=5
    )

    parser.add_argument(
        "--math-count",
        type=int,
        default=800
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.05
    )

    args = parser.parse_args()

    if not 0 <= args.variants <= 20:

        parser.error(
            "--variants must be between 0 and 20"
        )

    if not 0 <= args.math_count <= 3000:

        parser.error(
            "--math-count must be between 0 and 3000"
        )

    if not 0 < args.validation_ratio < 1:

        parser.error(
            "--validation-ratio must be between 0 and 1"
        )

    build(
        variants=args.variants,
        math_count=args.math_count,
        seed=args.seed,
        validation_ratio=args.validation_ratio
    )