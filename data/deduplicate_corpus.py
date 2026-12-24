import argparse
import hashlib
import json
import shutil
import tempfile
import unicodedata

from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

from data.analyze_duplicate_clusters import (
    verify_inputs,
    load_index,
    sha256_file
)


VERSION = "1.0"

HIGH_THRESHOLD = 0.85
CROSS_SPLIT_THRESHOLD = 0.70


def exact_fingerprint(text):

    # Preserve case, whitespace and code indentation.
    text = unicodedata.normalize(
        "NFC",
        text
    )

    text = text.replace(
        "\r\n",
        "\n"
    ).replace(
        "\r",
        "\n"
    )

    return hashlib.sha256(
        text.encode("utf-8")
    ).digest()


def scan_exact_duplicates(files, nodes):

    seen = {}

    duplicate_groups = {}

    statistics = {}

    seq = 0

    print("\nScanning exact duplicates...")

    for path in files:

        split = (
            "val"
            if path.stem.endswith("_val")
            else "train"
        )

        count = 0

        text_bytes = 0

        with path.open("rb") as f:

            for line in tqdm(
                f,
                desc=path.name,
                unit="doc"
            ):

                record = json.loads(line)

                seq += 1
                count += 1

                document_id = record["id"]

                text = record["text"]

                if not isinstance(document_id, str):

                    raise ValueError(
                        "Invalid document ID"
                    )

                if not isinstance(text, str):

                    raise ValueError(
                        "Invalid document text"
                    )

                text_bytes += len(
                    text.encode("utf-8")
                )

                node = {
                    "id": document_id,
                    "split": split,
                    "filename": path.name
                }

                if seq in nodes:

                    if nodes[seq] != node:

                        raise RuntimeError(
                            "MinHash document mapping mismatch"
                        )

                fingerprint = exact_fingerprint(
                    text
                )

                previous = seen.get(fingerprint)

                if previous is None:

                    seen[fingerprint] = (
                        seq,
                        node
                    )

                else:

                    previous_seq, previous_node = previous

                    nodes[previous_seq] = previous_node

                    nodes[seq] = node

                    if fingerprint not in duplicate_groups:

                        duplicate_groups[fingerprint] = [
                            previous_seq
                        ]

                    duplicate_groups[
                        fingerprint
                    ].append(seq)

        statistics[path.name] = {
            "documents": count,
            "text_bytes": text_bytes,
            "split": split
        }

    result = sorted(
        [
            sorted(members)

            for members
            in duplicate_groups.values()
        ],
        key=lambda members: members[0]
    )

    return result, statistics, seq


def choose_best(matches):

    return max(
        matches,
        key=lambda item: (
            item[1],
            -item[0]
        )
    )


def plan_exclusions(
    nodes,
    edges,
    exact_groups
):

    validation_matches = defaultdict(list)

    training_neighbors = defaultdict(list)

    group_for_node = {}

    for group_index, members in enumerate(
        exact_groups
    ):

        for seq in members:

            if seq in group_for_node:

                raise ValueError(
                    "Overlapping exact groups"
                )

            group_for_node[seq] = group_index

    for first, second, score in edges:

        a = nodes[first]
        b = nodes[second]

        first_split = a["split"]
        second_split = b["split"]

        if first_split != second_split:

            if score < CROSS_SPLIT_THRESHOLD:

                continue

            if first_split == "val":

                validation_seq = first
                training_seq = second

            else:

                validation_seq = second
                training_seq = first

            validation_matches[
                training_seq
            ].append(
                (validation_seq, score)
            )

        elif (
            first_split == "train"
            and score >= HIGH_THRESHOLD
        ):

            training_neighbors[first].append(
                (second, score)
            )

            training_neighbors[second].append(
                (first, score)
            )

    blocked = {}

    # Quarantine all directly detected
    # training-validation overlaps.
    for seq, matches in validation_matches.items():

        target, similarity = choose_best(
            matches
        )

        blocked[seq] = {
            "target": target,
            "similarity": similarity,
            "reason": "near_duplicate_of_validation",
            "via": None
        }

    # Include exact duplicates and exact-equivalent
    # copies of validation-matching training records.
    for members in exact_groups:

        val_members = sorted(
            seq
            for seq in members
            if nodes[seq]["split"] == "val"
        )

        train_members = sorted(
            seq
            for seq in members
            if nodes[seq]["split"] == "train"
        )

        if val_members:

            target = val_members[0]

            for seq in train_members:

                blocked[seq] = {
                    "target": target,
                    "similarity": 1.0,
                    "reason": "exact_duplicate_of_validation",
                    "via": None
                }

        else:

            anchors = [
                seq
                for seq in train_members
                if seq in blocked
            ]

            if not anchors:

                continue

            anchor = max(
                anchors,
                key=lambda seq: (
                    blocked[seq]["similarity"],
                    -seq
                )
            )

            evidence = blocked[anchor]

            for seq in train_members:

                if seq in blocked:

                    continue

                blocked[seq] = {
                    "target": evidence["target"],
                    "similarity": evidence["similarity"],
                    "reason": "exact_copy_of_validation_matching_training",
                    "via": anchor
                }

    retained = {
        seq
        for seq, node in nodes.items()
        if node["split"] == "val"
    }

    exact_representatives = {}

    exclusions = {}

    for seq in sorted(nodes):

        if nodes[seq]["split"] == "val":

            continue

        if seq in blocked:

            exclusions[seq] = blocked[seq]

            continue

        group_index = group_for_node.get(seq)

        # Prefer a directly equivalent retained record.
        if group_index in exact_representatives:

            target = exact_representatives[
                group_index
            ]

            exclusions[seq] = {
                "target": target,
                "similarity": 1.0,
                "reason": "exact_duplicate_of_retained_training",
                "via": None
            }

            continue

        high_matches = [
            (other, score)

            for other, score
            in training_neighbors[seq]

            if other in retained
        ]

        if high_matches:

            target, score = choose_best(
                high_matches
            )

            exclusions[seq] = {
                "target": target,
                "similarity": score,
                "reason": "near_duplicate_of_retained_training",
                "via": None
            }

            continue

        retained.add(seq)

        if group_index is not None:

            exact_representatives[
                group_index
            ] = seq

    removed = set(exclusions)

    # Verify that validation is never excluded.
    for seq in removed:

        if nodes[seq]["split"] != "train":

            raise RuntimeError(
                "Validation exclusion detected"
            )

        target = exclusions[seq]["target"]

        if target in removed:

            raise RuntimeError(
                "Exclusion references another excluded document"
            )

    # Verify all known cross-split matches are resolved.
    for first, second, score in edges:

        a = nodes[first]
        b = nodes[second]

        if a["split"] != b["split"]:

            training_seq = (
                first
                if a["split"] == "train"
                else second
            )

            if (
                score >= CROSS_SPLIT_THRESHOLD
                and training_seq not in removed
            ):

                raise RuntimeError(
                    "Unresolved detected validation overlap"
                )

        elif (
            a["split"] == "train"
            and score >= HIGH_THRESHOLD
        ):

            if (
                first not in removed
                and second not in removed
            ):

                raise RuntimeError(
                    "Unresolved high-similarity training pair"
                )

    # Verify exact duplicate groups.
    for members in exact_groups:

        kept_training = [
            seq
            for seq in members
            if (
                nodes[seq]["split"] == "train"
                and seq not in removed
            )
        ]

        has_validation = any(
            nodes[seq]["split"] == "val"
            for seq in members
        )

        if has_validation and kept_training:

            raise RuntimeError(
                "Unresolved exact validation duplicate"
            )

        if len(kept_training) > 1:

            raise RuntimeError(
                "Unresolved exact training duplicate"
            )

    manifest = []

    for seq, evidence in sorted(
        exclusions.items()
    ):

        node = nodes[seq]

        target = nodes[
            evidence["target"]
        ]

        entry = {
            "document_id": node["id"],
            "filename": node["filename"],
            "split": node["split"],
            "retained_document_id": target["id"],
            "retained_document_split": target["split"],
            "retained_document_file": target["filename"],
            "evidence_similarity": evidence["similarity"],
            "reason": evidence["reason"]
        }

        if evidence["via"] is not None:

            entry["via_exact_copy"] = nodes[
                evidence["via"]
            ]["id"]

        manifest.append(entry)

    ids = {
        entry["document_id"]

        for entry in manifest
    }

    if len(ids) != len(manifest):

        raise RuntimeError(
            "Duplicate quarantine IDs"
        )

    return manifest


def write_jsonl(path, records):

    with path.open(
        "w",
        encoding="utf-8"
    ) as f:

        for record in records:

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


def materialize_file(
    source,
    destination,
    excluded_ids
):

    counts = {
        "documents": 0,
        "excluded_documents": 0,
        "retained_documents": 0,
        "retained_text_bytes": 0,
        "excluded_text_bytes": 0
    }

    removed = set()

    validation = source.stem.endswith(
        "_val"
    )

    with source.open("rb") as reader:

        with destination.open("wb") as writer:

            for line in reader:

                record = json.loads(line)

                document_id = record["id"]

                text_bytes = len(
                    record["text"].encode("utf-8")
                )

                counts["documents"] += 1

                if document_id in excluded_ids:

                    if validation:

                        raise RuntimeError(
                            "Attempted validation exclusion"
                        )

                    removed.add(document_id)

                    counts["excluded_documents"] += 1

                    counts["excluded_text_bytes"] += (
                        text_bytes
                    )

                    continue

                writer.write(line)

                counts["retained_documents"] += 1

                counts["retained_text_bytes"] += (
                    text_bytes
                )

    counts["file_bytes"] = (
        destination.stat().st_size
    )

    counts["sha256"] = sha256_file(
        destination
    )

    return counts, removed


def run(args):

    root = Path("datasets/audited")

    run_dir = Path(args.run_dir)

    output = Path(args.output)

    if output.exists():

        raise FileExistsError(
            f"Output already exists: {output}"
        )

    if root.resolve() in output.resolve().parents:

        raise RuntimeError(
            "Output must not be inside audited corpus"
        )

    minhash_report = verify_inputs(
        run_dir,
        root
    )

    nodes, edges = load_index(
        run_dir,
        minhash_report
    )

    settings = minhash_report["settings"]

    files = [
        root / name

        for name in settings["file_order"]
    ]

    exact_groups, input_stats, scanned = (
        scan_exact_duplicates(
            files,
            nodes
        )
    )

    if scanned != minhash_report["documents"]:

        raise RuntimeError(
            "Exact audit document count mismatch"
        )

    print("\nBuilding exclusion plan...")

    manifest = plan_exclusions(
        nodes,
        edges,
        exact_groups
    )

    excluded_ids = {
        record["document_id"]
        for record in manifest
    }

    reasons = Counter(
        record["reason"]
        for record in manifest
    )

    print(
        "Exact duplicate groups:",
        len(exact_groups)
    )

    print(
        "Training documents to quarantine:",
        len(excluded_ids)
    )

    required_disk = sum(
        path.stat().st_size

        for path in files
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    available_disk = shutil.disk_usage(
        output.parent
    ).free

    if available_disk < required_disk + 100 * 1024**2:

        raise RuntimeError(
            "Insufficient free disk space"
        )

    staging = Path(
        tempfile.mkdtemp(
            prefix="nano_dedup_",
            dir=output.parent
        )
    )

    try:

        metadata = staging / "metadata"

        metadata.mkdir()

        result_files = {}

        observed_removed = set()

        print("\nMaterializing deduplicated corpus...")

        for source in files:

            destination = (
                staging / source.name
            )

            counts, removed = materialize_file(
                source,
                destination,
                excluded_ids
            )

            if (
                counts["documents"]
                != input_stats[source.name]["documents"]
            ):

                raise RuntimeError(
                    "Source document count changed"
                )

            if source.stem.endswith("_val"):

                original_hash = settings[
                    "file_hashes"
                ][source.name]

                if counts["sha256"] != original_hash:

                    raise RuntimeError(
                        "Validation bytes changed"
                    )

            if observed_removed & removed:

                raise RuntimeError(
                    "Quarantine ID found multiple times"
                )

            observed_removed.update(removed)

            result_files[source.name] = counts

            print(
                source.name,
                "| Kept:",
                counts["retained_documents"],
                "| Excluded:",
                counts["excluded_documents"]
            )

        if observed_removed != excluded_ids:

            raise RuntimeError(
                "Quarantine manifest mismatch"
            )

        total_kept = sum(
            record["retained_documents"]

            for record in result_files.values()
        )

        if total_kept + len(excluded_ids) != scanned:

            raise RuntimeError(
                "Final document count mismatch"
            )

        print("\nRechecking source corpus hashes...")

        for source in files:

            expected = settings[
                "file_hashes"
            ][source.name]

            actual = sha256_file(source)

            if actual != expected:

                raise RuntimeError(
                    f"Source corpus changed: {source.name}"
                )

        write_jsonl(
            metadata / "quarantine_manifest.jsonl",
            manifest
        )

        report = {
            "project": "Nano",
            "phase": "5.2.4B",
            "version": VERSION,
            "source": str(root),
            "output": str(output),

            "minhash_report_sha256": sha256_file(
                run_dir / "report.json"
            ),

            "tokenizer_sha256": settings[
                "tokenizer_sha256"
            ],

            "input_documents": scanned,
            "exact_audit_documents": scanned,

            "exact_duplicate_groups": len(
                exact_groups
            ),

            "exact_duplicate_group_members": sum(
                len(group)
                for group in exact_groups
            ),

            "training_documents_quarantined": len(
                excluded_ids
            ),

            "retained_documents": total_kept,

            "retained_text_bytes": sum(
                item["retained_text_bytes"]
                for item in result_files.values()
            ),

            "quarantine_reasons": dict(reasons),

            "validation_documents_excluded": 0,

            "checks": {
                "source_hashes_verified": True,
                "validation_bytes_preserved": True,
                "detected_cross_split_pairs_resolved": True,
                "high_similarity_training_pairs_resolved": True,
                "exact_training_duplicates_resolved": True,
                "quarantine_ids_verified": True,
                "document_counts_verified": True
            },

            "files": result_files,

            "quarantine_manifest_sha256": sha256_file(
                metadata / "quarantine_manifest.jsonl"
            ),

            "original_documents_deleted": 0,

            "completed": True
        }

        report_path = staging / "manifest.json"

        report_path.write_text(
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
        print("NANO CORPUS DEDUPLICATION COMPLETE")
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
        "--run-dir",
        default=(
            "datasets/audit_index/"
            "minhash_production_v1"
        )
    )

    parser.add_argument(
        "--output",
        default="datasets/deduplicated"
    )

    args = parser.parse_args()

    run(args)


if __name__ == "__main__":

    main()