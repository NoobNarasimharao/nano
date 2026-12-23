import os

os.environ.setdefault(
    "HF_HOME",
    os.path.abspath("datasets/cache")
)

import argparse
import hashlib
import json
import sqlite3
import unicodedata

from collections import Counter
from pathlib import Path

import regex

from datasets import load_dataset
from tqdm import tqdm


REPOSITORY = "LingoIITGN/IndicTalk"
CONFIG = "telugu"
LICENSE = "CC-BY-4.0"

OUTPUT_DIR = Path(
    "datasets/tinglish/conversations"
)

TELUGU_PATTERN = regex.compile(
    r"\p{Script=Telugu}"
)

LATIN_PATTERN = regex.compile(
    r"\p{Script=Latin}"
)

EMAIL_PATTERN = regex.compile(
    r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}"
)

PHONE_PATTERN = regex.compile(
    r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"
)


def clean_text(text):

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize(
        "NFC", text
    )

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\x00", "")
    text = text.replace("\ufeff", "")

    text = EMAIL_PATTERN.sub(
        "[EMAIL]", text
    )

    text = PHONE_PATTERN.sub(
        "[PHONE]", text
    )

    text = regex.sub(
        r"[ \t]+", " ", text
    )

    text = regex.sub(
        r"\n{3,}", "\n\n", text
    )

    return text.strip()


def normalize_conversation(row):

    conversation = row.get(
        "Conversation"
    )

    if not isinstance(conversation, list):
        return None

    if not 2 <= len(conversation) <= 100:
        return None

    turns = []

    for turn in conversation:

        if not isinstance(turn, dict):
            return None

        speaker = clean_text(
            turn.get("speaker")
        )

        text = clean_text(
            turn.get("text")
        )

        if not speaker or not text:
            return None

        if len(speaker) > 100:
            return None

        if len(text) > 20000:
            return None

        turns.append({
            "speaker": speaker,
            "text": text
        })

    speakers = {
        turn["speaker"]
        for turn in turns
    }

    if len(speakers) < 2:
        return None

    return turns


def classify_script(turns, declared_script):

    text = "\n".join(
        turn["text"] for turn in turns
    )

    telugu = len(
        TELUGU_PATTERN.findall(text)
    )

    latin = len(
        LATIN_PATTERN.findall(text)
    )

    declared = str(
        declared_script or ""
    ).strip().lower()

    if "roman" in declared:

        if latin == 0:
            return "unknown"

        if telugu / max(telugu + latin, 1) > 0.05:
            return "unknown"

        return "romanized"

    if telugu > 0 and latin > 0:
        return "native_mixed"

    if telugu > 0:
        return "native"

    return "unknown"


def collect(max_records=None):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    categories = [
        "romanized",
        "native_mixed",
        "native"
    ]

    outputs = {
        category: OUTPUT_DIR / (
            f"indictalk_{category}.jsonl"
        )
        for category in categories
    }

    existing = [
        str(path)
        for path in outputs.values()
        if path.exists()
    ]

    if existing:

        print("Output files already exist:")

        for path in existing:
            print(path)

        print(
            "Collection skipped to protect existing data."
        )

        return

    print("=" * 60)
    print("NANO INDICTALK COLLECTION")
    print("=" * 60)

    print("Repository:", REPOSITORY)
    print("Configuration:", CONFIG)
    print("License:", LICENSE)

    dataset = load_dataset(
        REPOSITORY,
        CONFIG,
        split="train",
        streaming=True
    )

    database = sqlite3.connect(
        OUTPUT_DIR / "dedup.sqlite",
        timeout=120
    )

    database.execute(
        "PRAGMA journal_mode=WAL"
    )

    database.execute(
        "PRAGMA synchronous=NORMAL"
    )

    database.execute(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY
        )
        """
    )

    database.execute(
        "DELETE FROM conversations"
    )

    database.commit()

    partials = {
        category: path.with_suffix(".partial")
        for category, path in outputs.items()
    }

    files = {}

    scanned = 0
    accepted = 0
    rejected = 0
    duplicates = 0

    counts = Counter()
    text_bytes = Counter()
    turn_counts = Counter()
    personas = Counter()
    declared_scripts = Counter()

    progress = tqdm(
        total=max_records,
        desc="Collecting IndicTalk",
        unit="conversation"
    )

    try:

        for category, path in partials.items():

            files[category] = path.open(
                "w",
                encoding="utf-8",
                newline="\n"
            )

        for row in dataset:

            scanned += 1

            if scanned == 1:

                print(
                    "\nAvailable fields:",
                    list(row)
                )

                required = {
                    "Persona",
                    "Script",
                    "Conversation"
                }

                if not required.issubset(row):

                    raise RuntimeError(
                        "Unexpected dataset schema"
                    )

            declared_script = str(
                row.get("Script") or ""
            )

            declared_scripts[
                declared_script
            ] += 1

            turns = normalize_conversation(
                row
            )

            if turns is None:

                rejected += 1
                continue

            category = classify_script(
                turns,
                declared_script
            )

            if category == "unknown":

                rejected += 1
                continue

            canonical = "\n".join(
                regex.sub(
                    r"\s+",
                    " ",
                    turn["text"]
                ).casefold().strip()
                for turn in turns
            )

            digest = hashlib.sha256(
                canonical.encode("utf-8")
            ).hexdigest()

            cursor = database.execute(
                """
                INSERT OR IGNORE
                INTO conversations VALUES (?)
                """,
                (digest,)
            )

            if cursor.rowcount == 0:

                duplicates += 1
                continue

            persona = clean_text(
                row.get("Persona")
            ) or "unknown"

            text = "\n".join(
                f"{turn['speaker']}: {turn['text']}"
                for turn in turns
            )

            record = {
                "id": digest,
                "text": text,
                "conversation": turns,
                "persona": persona,
                "declared_script": declared_script,
                "script_category": category,
                "language": (
                    "te-Latn"
                    if category == "romanized"
                    else "te"
                ),
                "category": "conversation",
                "source": "indictalk",
                "repository": REPOSITORY,
                "license": LICENSE,
                "provenance": "external_dataset",
                "human_verified": False,
                "split": "unassigned",
                "source_split": "train",
                "source_row": scanned
            }

            files[category].write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

            accepted += 1

            counts[category] += 1

            text_bytes[category] += len(
                text.encode("utf-8")
            )

            turn_counts[category] += len(turns)

            personas[persona] += 1

            progress.update(1)

            if accepted % 1000 == 0:

                database.commit()

                for file in files.values():
                    file.flush()

                progress.set_postfix(
                    romanized=counts["romanized"],
                    mixed=counts["native_mixed"],
                    native=counts["native"],
                    rejected=rejected,
                    duplicates=duplicates
                )

            if (
                max_records is not None
                and accepted >= max_records
            ):

                break

        database.commit()

        if accepted == 0:

            raise RuntimeError(
                "No valid conversations collected"
            )

        for file in files.values():
            file.close()

        for category, partial in partials.items():

            partial.replace(
                outputs[category]
            )

    finally:

        for file in files.values():

            if not file.closed:
                file.close()

        database.close()
        progress.close()

    report = {
        "repository": REPOSITORY,
        "configuration": CONFIG,
        "license": LICENSE,
        "scanned": scanned,
        "accepted": accepted,
        "rejected": rejected,
        "duplicates": duplicates,
        "declared_scripts": dict(
            declared_scripts
        ),
        "personas": dict(personas),
        "categories": {}
    }

    for category in categories:

        count = counts[category]

        report["categories"][category] = {
            "conversations": count,
            "turns": turn_counts[category],
            "average_turns": round(
                turn_counts[category] / max(count, 1),
                2
            ),
            "text_mib": round(
                text_bytes[category] / 1024**2,
                2
            ),
            "file_mib": round(
                outputs[category].stat().st_size
                / 1024**2,
                2
            ),
            "output": str(
                outputs[category]
            )
        }

    report["total_text_mib"] = round(
        sum(text_bytes.values()) / 1024**2,
        2
    )

    report_path = Path(
        "datasets/reports/indictalk.json"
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

    print("\n" + "=" * 60)
    print("INDICTALK COLLECTION COMPLETE")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Collect IndicTalk Telugu conversations"
    )

    parser.add_argument(
        "--max-records",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if (
        args.max_records is not None
        and args.max_records <= 0
    ):

        parser.error(
            "--max-records must be positive"
        )

    collect(args.max_records)