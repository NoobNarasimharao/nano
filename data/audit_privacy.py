import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import re
import shutil
import tempfile

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tqdm import tqdm

from data.quality_filter import repetition_ratio


VERSION = "1.0"


PATTERNS = {

    "email": re.compile(
        r"(?<![\w.+-])"
        r"[A-Za-z0-9._%+-]{1,64}"
        r"@[A-Za-z0-9.-]{1,253}"
        r"\.[A-Za-z]{2,24}\b"
    ),

    "indian_phone": re.compile(
        r"(?<!\d)"
        r"(?:\+91[\s-]?)"
        r"[6-9]\d{4}[\s-]?\d{5}"
        r"(?!\d)"
    ),

    "phone_context": re.compile(
        r"(?i)\b"
        r"(?:phone|mobile|telephone|contact)"
        r"(?:\s+(?:no|number))?"
        r"\s*[:=]\s*"
        r"(?:\+?\d{1,3}[\s-]?)?"
        r"\d[\d\s-]{7,16}\d"
    ),

    "aadhaar_context": re.compile(
        r"(?i)\b"
        r"(?:aadhaar|aadhar|uidai)"
        r"(?:\s+(?:no|number))?"
        r"\s*[:=]?\s*"
        r"\d{4}[\s-]?\d{4}[\s-]?\d{4}"
        r"(?!\d)"
    ),

    "pan_context": re.compile(
        r"(?i)\bPAN"
        r"(?:\s+(?:no|number|card))?"
        r"\s*[:=]\s*"
        r"[A-Z]{5}\d{4}[A-Z]\b"
    ),

    "passport_context": re.compile(
        r"(?i)\bpassport"
        r"(?:\s+(?:no|number))?"
        r"\s*[:=]\s*"
        r"[A-Z]\d{7}\b"
    ),

    "private_key": re.compile(
        r"-----BEGIN "
        r"(?:[A-Z0-9]+ )*"
        r"PRIVATE KEY-----"
    ),

    "credential_assignment": re.compile(
        r"""(?i)\b(?:api[_-]?key|api[_-]?secret|"""
        r"""access[_-]?token|client[_-]?secret|"""
        r"""password|auth[_-]?token)\s*[:=]\s*"""
        r"""["'][^"'\r\n]{12,512}["']"""
    ),

    "possible_access_token": re.compile(
        r"\b(?:"
        r"gh[pousr]_[A-Za-z0-9]{25,255}"
        r"|github_pat_[A-Za-z0-9_]{20,255}"
        r"|hf_[A-Za-z0-9]{25,255}"
        r")\b"
    ),

    "possible_cloud_access_key": re.compile(
        r"\b(?:AKIA|ASIA)"
        r"[A-Z0-9]{16}\b"
    ),

    "possible_jwt": re.compile(
        r"\beyJ[A-Za-z0-9_-]{8,}"
        r"\.[A-Za-z0-9_-]{8,}"
        r"\.[A-Za-z0-9_-]{8,}\b"
    ),

    "reserved_token": re.compile(
        r"<\|(?:pad|bos|eos|system|"
        r"user|assistant|end)\|>"
    ),

    "control_character": re.compile(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
    )
}


BARE_PHONE_PATTERN = re.compile(
    r"(?<!\d)[6-9]\d{9}(?!\d)"
)


HIGH_PRIORITY = {
    "private_key",
    "credential_assignment",
    "possible_access_token",
    "possible_cloud_access_key",
    "possible_jwt",
    "reserved_token",
    "invalid_unicode",
    "control_character",
    "empty_text"
}


def sha256_file(path):

    with Path(path).open("rb") as f:

        return hashlib.file_digest(
            f,
            "sha256"
        ).hexdigest()


def scan_text(text, category):

    flags = set()

    if not isinstance(text, str):

        raise TypeError(
            "Document text must be a string"
        )

    if not text.strip():

        flags.add("empty_text")

    if "\ufffd" in text:

        flags.add(
            "invalid_unicode"
        )

    for name, pattern in PATTERNS.items():

        if pattern.search(text):

            flags.add(name)

    # Avoid treating ordinary mathematical
    # numbers as probable phone numbers.
    if category not in {
        "mathematics",
        "programming"
    }:

        if BARE_PHONE_PATTERN.search(text):

            flags.add(
                "possible_bare_phone"
            )

        if repetition_ratio(text) > 0.40:

            flags.add(
                "excessive_repetition"
            )

    return sorted(flags)


def severity(flags):

    if HIGH_PRIORITY.intersection(flags):

        return "high_priority"

    if flags:

        return "review"

    return "no_flags"


def identify_category(filename):

    return filename.rsplit(
        "_",
        1
    )[0]


def verify_manifest(root):

    path = root / "manifest.json"

    manifest = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if manifest.get("completed") is not True:

        raise RuntimeError(
            "Deduplicated corpus is incomplete"
        )

    expected_names = set(
        manifest["files"]
    )

    actual_names = {
        item.name

        for item in root.glob("*.jsonl")
    }

    if expected_names != actual_names:

        raise RuntimeError(
            "Corpus file list mismatch"
        )

    print("Verifying deduplicated corpus...")

    for filename, info in manifest["files"].items():

        source = root / filename

        if source.stat().st_size != info["file_bytes"]:

            raise RuntimeError(
                f"File size mismatch: {filename}"
            )

        if sha256_file(source) != info["sha256"]:

            raise RuntimeError(
                f"File hash mismatch: {filename}"
            )

        print("Verified:", filename)

    tokenizer_hash = sha256_file(
        "artifacts/tokenizer/tokenizer.json"
    )

    if tokenizer_hash != manifest["tokenizer_sha256"]:

        raise RuntimeError(
            "Frozen tokenizer mismatch"
        )

    return manifest


def scan_file(
    path,
    expected,
    executor,
    output,
    batch_size,
    limit
):

    category = identify_category(
        path.stem
    )

    split = (
        "val"
        if path.stem.endswith("_val")
        else "train"
    )

    target = expected["retained_documents"]

    if limit is not None:

        target = min(target, limit)

    counts = Counter()

    flag_counts = Counter()

    scanned_bytes = 0

    with path.open("rb") as f:

        lines = f

        if limit is not None:

            lines = itertools.islice(
                f,
                limit
            )

        with tqdm(
            total=target,
            desc=path.name,
            unit="doc"
        ) as progress:

            while True:

                raw = list(
                    itertools.islice(
                        lines,
                        batch_size
                    )
                )

                if not raw:

                    break

                records = [
                    json.loads(line)
                    for line in raw
                ]

                texts = []

                for record in records:

                    if not isinstance(record["id"], str):

                        raise ValueError(
                            "Invalid document ID"
                        )

                    text = record["text"]

                    if not isinstance(text, str):

                        raise ValueError(
                            "Invalid document text"
                        )

                    texts.append(text)

                    scanned_bytes += len(
                        text.encode("utf-8")
                    )

                if executor is None:

                    results = [
                        scan_text(text, category)
                        for text in texts
                    ]

                else:

                    results = executor.map(
                        scan_text,
                        texts,
                        itertools.repeat(category),
                        chunksize=16
                    )

                for record, flags in zip(
                    records,
                    results
                ):

                    counts["documents"] += 1

                    level = severity(flags)

                    counts[level] += 1

                    if not flags:

                        continue

                    counts["flagged_documents"] += 1

                    flag_counts.update(flags)

                    # Never save raw text, matched
                    # values or text excerpts.
                    entry = {
                        "document_id": record["id"],
                        "filename": path.name,
                        "split": split,
                        "category": category,
                        "severity": level,
                        "flags": flags
                    }

                    output.write(
                        json.dumps(
                            entry,
                            ensure_ascii=False
                        ) + "\n"
                    )

                progress.update(len(records))

    if counts["documents"] != target:

        raise RuntimeError(
            f"Document count mismatch: {path.name}"
        )

    if limit is None:

        if scanned_bytes != expected["retained_text_bytes"]:

            raise RuntimeError(
                f"Text byte count mismatch: {path.name}"
            )

    if (
        counts["no_flags"]
        + counts["flagged_documents"]
        != counts["documents"]
    ):

        raise RuntimeError(
            "Flag count reconciliation failed"
        )

    return {
        "split": split,
        "category": category,
        "documents": counts["documents"],
        "text_bytes": scanned_bytes,
        "no_flags": counts["no_flags"],
        "flagged_documents": counts["flagged_documents"],
        "high_priority_documents": counts["high_priority"],
        "review_documents": counts["review"],
        "flag_counts": dict(
            flag_counts.most_common()
        )
    }


def run(args):

    root = Path(
        "datasets/deduplicated"
    )

    output = (
        Path("datasets/audit_index")
        / args.run_name
    )

    if output.exists():

        raise FileExistsError(
            f"Output already exists: {output}"
        )

    manifest = verify_manifest(root)

    files = sorted(
        manifest["files"],
        key=lambda name: (
            not name.endswith("_val.jsonl"),
            name
        )
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    staging = Path(
        tempfile.mkdtemp(
            prefix="nano_privacy_",
            dir=output.parent
        )
    )

    executor = None

    try:

        if args.workers > 1:

            executor = ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=mp.get_context("spawn")
            )

        results = {}

        print("\n" + "=" * 60)
        print("NANO PRIVACY AND QUALITY AUDIT")
        print("=" * 60)

        print("Workers:", args.workers)
        print("Batch size:", args.batch_size)
        print("Limit per file:", args.limit)

        with (
            staging / "flags.jsonl"
        ).open(
            "w",
            encoding="utf-8"
        ) as f:

            for filename in files:

                results[filename] = scan_file(
                    root / filename,
                    manifest["files"][filename],
                    executor,
                    f,
                    args.batch_size,
                    args.limit
                )

        totals = Counter()

        flags = Counter()

        split_totals = defaultdict_counter()

        for item in results.values():

            for key in [
                "documents",
                "text_bytes",
                "no_flags",
                "flagged_documents",
                "high_priority_documents",
                "review_documents"
            ]:

                totals[key] += item[key]

                split_totals[
                    item["split"]
                ][key] += item[key]

            flags.update(
                item["flag_counts"]
            )

        if args.limit is None:

            if (
                totals["documents"]
                != manifest["retained_documents"]
            ):

                raise RuntimeError(
                    "Full corpus document count mismatch"
                )

            if (
                totals["text_bytes"]
                != manifest["retained_text_bytes"]
            ):

                raise RuntimeError(
                    "Full corpus text byte mismatch"
                )

        print("\nRechecking corpus hashes...")

        for filename in files:

            actual = sha256_file(
                root / filename
            )

            expected = manifest[
                "files"
            ][filename]["sha256"]

            if actual != expected:

                raise RuntimeError(
                    f"Source changed: {filename}"
                )

        report = {
            "project": "Nano",
            "phase": "5.2.5A",
            "version": VERSION,
            "mode": "analysis_only",

            "full_corpus_audit": (
                args.limit is None
            ),

            "limit_per_file": args.limit,

            "source_manifest_sha256": sha256_file(
                root / "manifest.json"
            ),

            "tokenizer_sha256": manifest[
                "tokenizer_sha256"
            ],

            "totals": dict(totals),

            "flag_counts": dict(
                flags.most_common()
            ),

            "split_totals": {
                split: dict(counts)

                for split, counts
                in split_totals.items()
            },

            "files": results,

            "flags_sha256": sha256_file(
                staging / "flags.jsonl"
            ),

            "sensitive_values_logged": False,
            "documents_modified": 0,
            "documents_removed": 0,

            "checks": {
                "source_hashes_verified": True,
                "document_counts_verified": True,
                "tokenizer_verified": True
            },

            "limitations": [
                "Pattern matches are potential findings.",
                "No independent PII classifier.",
                "No comprehensive content safety classification.",
                "Only training text was scanned, not all metadata."
            ],

            "completed": True
        }

        (
            staging / "report.json"
        ).write_text(
            json.dumps(
                report,
                indent=4,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        if output.exists():

            raise FileExistsError(output)

        staging.rename(output)

        print("\n" + "=" * 60)
        print("NANO PRIVACY AUDIT COMPLETE")
        print("=" * 60)

        print(
            json.dumps(
                report,
                indent=4
            )
        )

        print(
            "\nReport:",
            output / "report.json"
        )

    finally:

        if executor is not None:

            executor.shutdown(
                wait=True,
                cancel_futures=True
            )

        if staging.exists():

            shutil.rmtree(staging)


def defaultdict_counter():

    from collections import defaultdict

    return defaultdict(Counter)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workers",
        type=int,
        default=8
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--run-name",
        required=True
    )

    args = parser.parse_args()

    if args.workers < 1:

        parser.error(
            "Workers must be positive"
        )

    if args.batch_size < 1:

        parser.error(
            "Batch size must be positive"
        )

    if args.limit is not None and args.limit < 1:

        parser.error(
            "Limit must be positive"
        )

    if (
        Path(args.run_name).name != args.run_name
        or args.run_name in {".", "..", ""}
    ):

        parser.error("Invalid run name")

    run(args)


if __name__ == "__main__":

    main()