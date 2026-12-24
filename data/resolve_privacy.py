import argparse
import json
import shutil
import tempfile

from collections import Counter, defaultdict
from pathlib import Path

from data.audit_privacy import (
    sha256_file,
    verify_manifest,
    severity
)


VERSION = "1.0"


def load_flags(path, report):

    if sha256_file(path) != report["flags_sha256"]:

        raise RuntimeError(
            "Privacy flags hash mismatch"
        )

    flagged = {}

    counts = Counter()

    levels = Counter()

    file_counts = Counter()

    allowed_files = set(
        report["files"]
    )

    with path.open(
        encoding="utf-8"
    ) as f:

        for line in f:

            entry = json.loads(line)

            document_id = entry["document_id"]

            filename = entry["filename"]

            split = entry["split"]

            flags = entry["flags"]

            level = entry["severity"]

            if not isinstance(document_id, str):

                raise ValueError(
                    "Invalid flagged document ID"
                )

            if document_id in flagged:

                raise RuntimeError(
                    "Duplicate privacy flag ID"
                )

            if filename not in allowed_files:

                raise RuntimeError(
                    "Unknown flagged corpus file"
                )

            expected_split = (
                "val"
                if filename.endswith("_val.jsonl")
                else "train"
            )

            if split != expected_split:

                raise RuntimeError(
                    "Flag split mismatch"
                )

            if (
                not isinstance(flags, list)
                or not flags
                or not all(
                    isinstance(flag, str)
                    for flag in flags
                )
                or len(set(flags)) != len(flags)
            ):

                raise ValueError(
                    "Invalid privacy flags"
                )

            if severity(flags) != level:

                raise RuntimeError(
                    "Privacy severity mismatch"
                )

            # Retain metadata only.
            flagged[document_id] = {
                "document_id": document_id,
                "filename": filename,
                "split": split,
                "severity": level,
                "flags": flags
            }

            counts.update(flags)

            levels[level] += 1

            file_counts[filename] += 1

    totals = report["totals"]

    if len(flagged) != totals["flagged_documents"]:

        raise RuntimeError(
            "Flagged document count mismatch"
        )

    if dict(counts) != report["flag_counts"]:

        raise RuntimeError(
            "Flag category count mismatch"
        )

    if (
        levels["high_priority"]
        != totals["high_priority_documents"]
    ):

        raise RuntimeError(
            "High-priority count mismatch"
        )

    if (
        levels["review"]
        != totals["review_documents"]
    ):

        raise RuntimeError(
            "Review count mismatch"
        )

    for filename, info in report["files"].items():

        expected = info["flagged_documents"]

        if file_counts[filename] != expected:

            raise RuntimeError(
                f"Flag count mismatch: {filename}"
            )

    return flagged


def verify_privacy_report(
    source,
    manifest,
    audit_dir
):

    report_path = (
        audit_dir / "report.json"
    )

    report = json.loads(
        report_path.read_text(
            encoding="utf-8"
        )
    )

    if report.get("completed") is not True:

        raise RuntimeError(
            "Privacy audit incomplete"
        )

    if report.get("full_corpus_audit") is not True:

        raise RuntimeError(
            "Full corpus audit required"
        )

    expected_hash = sha256_file(
        source / "manifest.json"
    )

    if (
        report["source_manifest_sha256"]
        != expected_hash
    ):

        raise RuntimeError(
            "Privacy audit source mismatch"
        )

    if (
        report["tokenizer_sha256"]
        != manifest["tokenizer_sha256"]
    ):

        raise RuntimeError(
            "Tokenizer mismatch"
        )

    if (
        report["totals"]["documents"]
        != manifest["retained_documents"]
    ):

        raise RuntimeError(
            "Input document count mismatch"
        )

    if (
        report["totals"]["text_bytes"]
        != manifest["retained_text_bytes"]
    ):

        raise RuntimeError(
            "Input text byte count mismatch"
        )

    if set(report["files"]) != set(manifest["files"]):

        raise RuntimeError(
            "Privacy report file list mismatch"
        )

    for filename, info in report["files"].items():

        original = manifest["files"][filename]

        if (
            info["documents"]
            != original["retained_documents"]
        ):

            raise RuntimeError(
                f"Document mismatch: {filename}"
            )

        if (
            info["text_bytes"]
            != original["retained_text_bytes"]
        ):

            raise RuntimeError(
                f"Text byte mismatch: {filename}"
            )

    return report


def materialize_privacy_file(
    source,
    destination,
    flagged
):

    result = {
        "documents": 0,
        "retained_documents": 0,
        "excluded_documents": 0,
        "retained_text_bytes": 0,
        "excluded_text_bytes": 0
    }

    excluded_ids = set()

    with source.open("rb") as reader:

        with destination.open("wb") as writer:

            for line in reader:

                record = json.loads(line)

                document_id = record["id"]

                text = record["text"]

                text_bytes = len(
                    text.encode("utf-8")
                )

                result["documents"] += 1

                flagged_entry = flagged.get(
                    document_id
                )

                if flagged_entry is not None:

                    if (
                        flagged_entry["filename"]
                        != source.name
                    ):

                        raise RuntimeError(
                            "Flag references wrong source file"
                        )

                    if document_id in excluded_ids:

                        raise RuntimeError(
                            "Repeated flagged document"
                        )

                    excluded_ids.add(
                        document_id
                    )

                    result["excluded_documents"] += 1

                    result["excluded_text_bytes"] += (
                        text_bytes
                    )

                    continue

                # Preserve retained records
                # byte-for-byte.
                writer.write(line)

                result["retained_documents"] += 1

                result["retained_text_bytes"] += (
                    text_bytes
                )

    if (
        result["documents"]
        != result["retained_documents"]
        + result["excluded_documents"]
    ):

        raise RuntimeError(
            "Document reconciliation failed"
        )

    result["file_bytes"] = (
        destination.stat().st_size
    )

    result["sha256"] = sha256_file(
        destination
    )

    return result, excluded_ids


def run(args):

    source = Path(
        "datasets/deduplicated"
    )

    audit_dir = Path(
        args.audit_dir
    )

    output = Path(
        args.output
    )

    if output.exists():

        raise FileExistsError(
            f"Output already exists: {output}"
        )

    if source.resolve() in output.resolve().parents:

        raise RuntimeError(
            "Output cannot be inside input corpus"
        )

    manifest = verify_manifest(
        source
    )

    privacy_report = verify_privacy_report(
        source,
        manifest,
        audit_dir
    )

    flagged = load_flags(
        audit_dir / "flags.jsonl",
        privacy_report
    )

    print("\n" + "=" * 60)
    print("NANO PRIVACY RESOLUTION")
    print("=" * 60)

    print(
        "Input documents:",
        manifest["retained_documents"]
    )

    print(
        "Documents to quarantine:",
        len(flagged)
    )

    files = sorted(
        manifest["files"],
        key=lambda filename: (
            not filename.endswith("_val.jsonl"),
            filename
        )
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    required_disk = sum(
        (source / filename).stat().st_size

        for filename in files
    )

    if (
        shutil.disk_usage(output.parent).free
        < required_disk + 100 * 1024**2
    ):

        raise RuntimeError(
            "Insufficient disk space"
        )

    staging = Path(
        tempfile.mkdtemp(
            prefix="nano_privacy_resolution_",
            dir=output.parent
        )
    )

    try:

        metadata = staging / "metadata"

        metadata.mkdir()

        file_results = {}

        excluded_ids = set()

        split_totals = defaultdict(Counter)

        for filename in files:

            counts, removed = (
                materialize_privacy_file(
                    source / filename,
                    staging / filename,
                    flagged
                )
            )

            expected = privacy_report[
                "files"
            ][filename]

            if (
                counts["documents"]
                != expected["documents"]
            ):

                raise RuntimeError(
                    f"Source count mismatch: {filename}"
                )

            if (
                counts["excluded_documents"]
                != expected["flagged_documents"]
            ):

                raise RuntimeError(
                    f"Exclusion count mismatch: {filename}"
                )

            if excluded_ids & removed:

                raise RuntimeError(
                    "Duplicate excluded document ID"
                )

            excluded_ids.update(removed)

            file_results[filename] = counts

            split = (
                "val"
                if filename.endswith("_val.jsonl")
                else "train"
            )

            for key in [
                "documents",
                "retained_documents",
                "excluded_documents",
                "retained_text_bytes",
                "excluded_text_bytes"
            ]:

                split_totals[split][key] += counts[key]

            print(
                filename,
                "| Kept:",
                counts["retained_documents"],
                "| Quarantined:",
                counts["excluded_documents"]
            )

        if excluded_ids != set(flagged):

            raise RuntimeError(
                "Quarantine ID mismatch"
            )

        retained_documents = sum(
            item["retained_documents"]

            for item in file_results.values()
        )

        retained_text_bytes = sum(
            item["retained_text_bytes"]

            for item in file_results.values()
        )

        if (
            retained_documents + len(excluded_ids)
            != manifest["retained_documents"]
        ):

            raise RuntimeError(
                "Final document count mismatch"
            )

        if (
            retained_documents
            != privacy_report["totals"]["no_flags"]
        ):

            raise RuntimeError(
                "Unflagged document count mismatch"
            )

        print("\nRechecking source corpus hashes...")

        for filename in files:

            actual = sha256_file(
                source / filename
            )

            expected = manifest[
                "files"
            ][filename]["sha256"]

            if actual != expected:

                raise RuntimeError(
                    f"Source file changed: {filename}"
                )

        quarantine_path = (
            metadata / "quarantine_manifest.jsonl"
        )

        with quarantine_path.open(
            "w",
            encoding="utf-8"
        ) as f:

            for document_id in sorted(flagged):

                f.write(
                    json.dumps(
                        flagged[document_id],
                        ensure_ascii=False
                    ) + "\n"
                )

        report = {
            "project": "Nano",
            "phase": "5.2.5B",
            "version": VERSION,

            "policy": "quarantine_all_detected_flags",

            "source": str(source),

            "output": str(output),

            "source_manifest_sha256": sha256_file(
                source / "manifest.json"
            ),

            "privacy_report_sha256": sha256_file(
                audit_dir / "report.json"
            ),

            "tokenizer_sha256": manifest[
                "tokenizer_sha256"
            ],

            "input_documents": manifest[
                "retained_documents"
            ],

            "quarantined_documents": len(
                excluded_ids
            ),

            "retained_documents": retained_documents,

            "retained_text_bytes": retained_text_bytes,

            "split_totals": {
                split: dict(counts)

                for split, counts
                in split_totals.items()
            },

            "files": file_results,

            "quarantine_manifest_sha256": sha256_file(
                quarantine_path
            ),

            "checks": {
                "source_hashes_verified": True,
                "privacy_report_verified": True,
                "flag_counts_verified": True,
                "quarantine_ids_verified": True,
                "document_counts_verified": True,
                "retained_records_not_modified": True
            },

            "validation_version_changed": (
                split_totals["val"][
                    "excluded_documents"
                ] > 0
            ),

            "original_documents_deleted": 0,

            "sensitive_values_logged": False,

            "completed": True
        }

        (
            staging / "manifest.json"
        ).write_text(
            json.dumps(
                report,
                indent=4
            ),
            encoding="utf-8"
        )

        if output.exists():

            raise FileExistsError(output)

        staging.rename(output)

        print("\n" + "=" * 60)
        print("NANO PRIVACY RESOLUTION COMPLETE")
        print("=" * 60)

        print(
            json.dumps(
                report,
                indent=4
            )
        )

        print("\nOriginal corpus preserved.")

    finally:

        if staging.exists():

            shutil.rmtree(staging)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audit-dir",
        default=(
            "datasets/audit_index/"
            "privacy_production_v1"
        )
    )

    parser.add_argument(
        "--output",
        default="datasets/privacy_filtered"
    )

    args = parser.parse_args()

    run(args)


if __name__ == "__main__":

    main()