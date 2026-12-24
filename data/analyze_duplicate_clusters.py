import argparse
import hashlib
import json
import sqlite3

from collections import defaultdict, Counter
from pathlib import Path

from tqdm import tqdm


VERSION = "1.0"

REVIEW_THRESHOLD = 0.70
HIGH_THRESHOLD = 0.85


def sha256_file(path):

    with Path(path).open("rb") as f:

        return hashlib.file_digest(
            f,
            "sha256"
        ).hexdigest()


class UnionFind:

    def __init__(self):

        self.parent = {}
        self.size = {}

    def add(self, node):

        if node not in self.parent:

            self.parent[node] = node
            self.size[node] = 1

    def find(self, node):

        self.add(node)

        while self.parent[node] != node:

            self.parent[node] = self.parent[
                self.parent[node]
            ]

            node = self.parent[node]

        return node

    def union(self, first, second):

        a = self.find(first)
        b = self.find(second)

        if a == b:
            return

        if self.size[a] < self.size[b]:

            a, b = b, a

        self.parent[b] = a

        self.size[a] += self.size[b]

    def groups(self):

        result = defaultdict(list)

        for node in self.parent:

            result[self.find(node)].append(node)

        return sorted(
            [
                sorted(members)
                for members in result.values()
            ],
            key=lambda members: members[0]
        )


def analyze_graph(nodes, edges):

    uf = UnionFind()

    high_neighbors = defaultdict(list)

    cross_split_edges = []

    review_edges = []

    edge_types = Counter()

    cross_split_training = set()

    for first, second, similarity in edges:

        if first not in nodes or second not in nodes:

            raise ValueError(
                "Unknown document in duplicate edge"
            )

        if first == second:

            raise ValueError("Self duplicate detected")

        if not REVIEW_THRESHOLD <= similarity <= 1.0:

            raise ValueError("Invalid similarity")

        a = nodes[first]
        b = nodes[second]

        uf.union(first, second)

        pair = {
            "first_id": a["id"],
            "second_id": b["id"],
            "first_split": a["split"],
            "second_split": b["split"],
            "first_file": a["filename"],
            "second_file": b["filename"],
            "jaccard_similarity": similarity
        }

        cross_split = a["split"] != b["split"]

        if cross_split:

            cross_split_edges.append(pair)

            edge_types["cross_split"] += 1

            training_seq = (
                first
                if a["split"] == "train"
                else second
            )

            cross_split_training.add(
                training_seq
            )

        elif a["split"] == "val":

            edge_types["validation_validation"] += 1

        else:

            edge_types["training_training"] += 1

        if similarity >= HIGH_THRESHOLD:

            high_neighbors[first].append(
                (second, similarity)
            )

            high_neighbors[second].append(
                (first, similarity)
            )

        else:

            review_edges.append(pair)

    groups = uf.groups()

    component_for_node = {}

    clusters = []

    for members in groups:

        cluster_id = (
            f"cluster_{members[0]:06d}"
        )

        split_counts = Counter(
            nodes[member]["split"]
            for member in members
        )

        filenames = Counter(
            nodes[member]["filename"]
            for member in members
        )

        cluster = {
            "cluster_id": cluster_id,
            "size": len(members),
            "training_documents": split_counts["train"],
            "validation_documents": split_counts["val"],
            "cross_split": (
                split_counts["train"] > 0
                and split_counts["val"] > 0
            ),
            "matched_pairs": 0,
            "high_similarity_pairs": 0,
            "review_pairs": 0,
            "files": dict(filenames),

            "members": [
                nodes[member]["id"]
                for member in members
            ]
        }

        clusters.append(cluster)

        for member in members:

            component_for_node[member] = cluster

    for first, second, similarity in edges:

        cluster = component_for_node[first]

        cluster["matched_pairs"] += 1

        if similarity >= HIGH_THRESHOLD:

            cluster["high_similarity_pairs"] += 1

        else:

            cluster["review_pairs"] += 1

    # Validation documents are always retained.
    retained = {
        seq
        for seq, node in nodes.items()
        if node["split"] == "val"
    }

    proposals = []

    # Deterministic training document order.
    training_nodes = sorted(
        seq
        for seq, node in nodes.items()
        if node["split"] == "train"
    )

    for seq in training_nodes:

        node = nodes[seq]

        # First prioritize direct validation matches.
        validation_matches = [

            (other, similarity)

            for other, similarity in high_neighbors[seq]

            if nodes[other]["split"] == "val"
        ]

        if validation_matches:

            matched_to, similarity = max(
                validation_matches,
                key=lambda item: (
                    item[1],
                    -item[0]
                )
            )

            reason = (
                "direct_high_similarity_to_validation"
            )

        else:

            # A training document may only be proposed
            # for exclusion against a retained document.
            training_matches = [

                (other, similarity)

                for other, similarity
                in high_neighbors[seq]

                if (
                    other in retained
                    and nodes[other]["split"] == "train"
                )
            ]

            if not training_matches:

                retained.add(seq)

                continue

            matched_to, similarity = max(
                training_matches,
                key=lambda item: (
                    item[1],
                    -item[0]
                )
            )

            reason = (
                "direct_high_similarity_to_retained_training"
            )

        proposals.append({
            "document_id": node["id"],
            "split": node["split"],
            "filename": node["filename"],
            "matched_to": nodes[matched_to]["id"],
            "matched_to_split": nodes[matched_to]["split"],
            "matched_to_file": nodes[matched_to]["filename"],
            "jaccard_similarity": similarity,
            "reason": reason,

            "cluster_id": component_for_node[
                seq
            ]["cluster_id"],

            "action": "proposed_exclusion"
        })

    reasons = Counter(
        proposal["reason"]
        for proposal in proposals
    )

    cluster_sizes = Counter(
        cluster["size"]
        for cluster in clusters
    )

    statistics = {
        "unique_documents_in_matches": len(nodes),
        "matched_pairs": len(edges),

        "clusters": len(clusters),

        "cross_split_clusters": sum(
            cluster["cross_split"]
            for cluster in clusters
        ),

        "largest_cluster": max(
            cluster_sizes,
            default=0
        ),

        "cluster_size_distribution": dict(
            sorted(cluster_sizes.items())
        ),

        "pair_types": dict(edge_types),

        "unique_cross_split_training_documents": len(
            cross_split_training
        ),

        "manual_review_pairs": len(review_edges),

        "proposed_training_exclusions": len(
            proposals
        ),

        "proposed_validation_exclusions": 0,

        "proposal_reasons": dict(reasons),

        "documents_removed": 0
    }

    return {
        "clusters": clusters,
        "proposals": proposals,
        "cross_split_edges": cross_split_edges,
        "review_edges": review_edges,
        "statistics": statistics
    }


def verify_inputs(run_dir, corpus_dir):

    report_path = run_dir / "report.json"

    report = json.loads(
        report_path.read_text(
            encoding="utf-8"
        )
    )

    if report.get("completed") is not True:

        raise RuntimeError(
            "MinHash production run is incomplete"
        )

    settings = report["settings"]

    if settings["limit_per_file"] is not None:

        raise RuntimeError(
            "Expected full corpus production index"
        )

    if settings["review_threshold"] != REVIEW_THRESHOLD:

        raise RuntimeError(
            "Review threshold mismatch"
        )

    if settings["high_threshold"] != HIGH_THRESHOLD:

        raise RuntimeError(
            "High similarity threshold mismatch"
        )

    expected_files = settings["file_hashes"]

    actual_files = {
        path.name
        for path in corpus_dir.glob("*.jsonl")
    }

    if actual_files != set(expected_files):

        raise RuntimeError(
            "Corpus file list mismatch"
        )

    print("Verifying source corpus hashes...")

    for filename, expected in expected_files.items():

        actual = sha256_file(
            corpus_dir / filename
        )

        if actual != expected:

            raise RuntimeError(
                f"Corpus hash mismatch: {filename}"
            )

        print("Verified:", filename)

    manifest = json.loads(
        Path(
            "artifacts/tokenizer/manifest.json"
        ).read_text(encoding="utf-8")
    )

    if (
        manifest["sha256"]
        != settings["tokenizer_sha256"]
    ):

        raise RuntimeError(
            "Tokenizer manifest mismatch"
        )

    tokenizer_hash = sha256_file(
        "artifacts/tokenizer/tokenizer.json"
    )

    if tokenizer_hash != manifest["sha256"]:

        raise RuntimeError(
            "Frozen tokenizer hash mismatch"
        )

    return report


def load_index(run_dir, report):

    path = (
        run_dir / "duplicates.sqlite"
    ).resolve()

    uri = path.as_uri() + "?mode=ro"

    db = sqlite3.connect(
        uri,
        uri=True
    )

    try:

        db.execute(
            "PRAGMA query_only=ON"
        )

        integrity = db.execute(
            "PRAGMA quick_check"
        ).fetchone()[0]

        if integrity != "ok":

            raise RuntimeError(
                "SQLite integrity failure"
            )

        settings = db.execute(
            """
            SELECT value
            FROM metadata
            WHERE key = 'settings'
            """
        ).fetchone()

        if settings is None:

            raise RuntimeError(
                "Index metadata missing"
            )

        if json.loads(settings[0]) != report["settings"]:

            raise RuntimeError(
                "Index/report settings mismatch"
            )

        doc_count = db.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]

        if (
            doc_count != report["documents"]
            or doc_count
            != report["settings"]["expected_documents"]
        ):

            raise RuntimeError(
                "Document count mismatch"
            )

        query = """
            SELECT
                a.seq,
                b.seq,
                m.jaccard,

                a.document_id,
                a.split,
                a.filename,

                b.document_id,
                b.split,
                b.filename

            FROM matches m

            JOIN documents a
                ON a.seq = m.first_seq

            JOIN documents b
                ON b.seq = m.second_seq

            ORDER BY a.seq, b.seq
        """

        nodes = {}

        edges = []

        seen = set()

        for row in tqdm(
            db.execute(query),
            total=report["matched_pairs"],
            desc="Loading duplicate graph"
        ):

            first, second, similarity = row[:3]

            if first >= second:

                raise RuntimeError(
                    "Invalid duplicate ordering"
                )

            if (first, second) in seen:

                raise RuntimeError(
                    "Repeated duplicate edge"
                )

            seen.add((first, second))

            for seq, document_id, split, filename in [
                (first, row[3], row[4], row[5]),
                (second, row[6], row[7], row[8])
            ]:

                if split not in {"train", "val"}:

                    raise RuntimeError(
                        "Invalid split"
                    )

                nodes[seq] = {
                    "id": document_id,
                    "split": split,
                    "filename": filename
                }

            edges.append(
                (first, second, similarity)
            )

        if len(edges) != report["matched_pairs"]:

            raise RuntimeError(
                "Match count mismatch"
            )

        high_count = sum(
            score >= HIGH_THRESHOLD
            for _, _, score in edges
        )

        if high_count != report["high_similarity_pairs"]:

            raise RuntimeError(
                "High similarity count mismatch"
            )

        cross_count = sum(

            nodes[first]["split"]
            != nodes[second]["split"]

            for first, second, _ in edges
        )

        if cross_count != report["cross_split_pairs"]:

            raise RuntimeError(
                "Cross-split count mismatch"
            )

        return nodes, edges

    finally:

        db.close()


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


def run(run_dir, output):

    if output.exists():

        raise FileExistsError(
            f"Output already exists: {output}"
        )

    corpus_dir = Path(
        "datasets/audited"
    )

    input_report = verify_inputs(
        run_dir,
        corpus_dir
    )

    nodes, edges = load_index(
        run_dir,
        input_report
    )

    print("\nAnalyzing duplicate clusters...")

    result = analyze_graph(
        nodes,
        edges
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    write_jsonl(
        output / "clusters.jsonl",
        result["clusters"]
    )

    write_jsonl(
        output / "proposed_exclusions.jsonl",
        result["proposals"]
    )

    write_jsonl(
        output / "cross_split_pairs.jsonl",
        result["cross_split_edges"]
    )

    write_jsonl(
        output / "review_pairs.jsonl",
        result["review_edges"]
    )

    report = {
        "project": "Nano",
        "phase": "5.2.4A",
        "version": VERSION,
        "mode": "analysis_only",
        "input_report_sha256": sha256_file(
            run_dir / "report.json"
        ),
        "corpus_documents": input_report["documents"],
        "minhash_ineligible_documents": (
            input_report["ineligible_documents"]
        ),
        "review_threshold": REVIEW_THRESHOLD,
        "high_threshold": HIGH_THRESHOLD,

        **result["statistics"],

        "completed": True
    }

    report_path = output / "report.json"

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("NANO DUPLICATE CLUSTER ANALYSIS")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=4
        )
    )

    print("\nReport:", report_path)

    print(
        "Original corpus preserved."
    )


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
        default=(
            "datasets/audit_index/"
            "duplicate_resolution_v1"
        )
    )

    args = parser.parse_args()

    run(
        Path(args.run_dir),
        Path(args.output)
    )


if __name__ == "__main__":

    main()