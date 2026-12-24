from data.analyze_duplicate_clusters import (
    UnionFind,
    analyze_graph
)


def document(seq, split="train"):

    return {
        "id": f"doc_{seq}",
        "split": split,
        "filename": f"english_{split}.jsonl"
    }


def test_union_find():

    uf = UnionFind()

    uf.union(1, 2)
    uf.union(2, 3)
    uf.union(4, 5)

    assert uf.groups() == [
        [1, 2, 3],
        [4, 5]
    ]


def test_single_cluster():

    nodes = {
        1: document(1),
        2: document(2)
    }

    result = analyze_graph(
        nodes,
        [(1, 2, 0.95)]
    )

    assert len(result["clusters"]) == 1

    assert result["clusters"][0]["size"] == 2


def test_validation_priority():

    nodes = {
        1: document(1, "train"),
        2: document(2, "val")
    }

    result = analyze_graph(
        nodes,
        [(1, 2, 0.94)]
    )

    proposal = result["proposals"][0]

    assert proposal["document_id"] == "doc_1"

    assert proposal["matched_to"] == "doc_2"

    assert proposal["matched_to_split"] == "val"


def test_preserve_validation():

    nodes = {
        1: document(1, "val"),
        2: document(2, "val")
    }

    result = analyze_graph(
        nodes,
        [(1, 2, 0.99)]
    )

    assert result["proposals"] == []

    assert (
        result["statistics"][
            "proposed_validation_exclusions"
        ] == 0
    )


def test_review_threshold():

    nodes = {
        1: document(1),
        2: document(2)
    }

    result = analyze_graph(
        nodes,
        [(1, 2, 0.79)]
    )

    assert result["proposals"] == []

    assert len(result["review_edges"]) == 1


def test_nontransitive_exclusion():

    nodes = {
        1: document(1),
        2: document(2),
        3: document(3)
    }

    edges = [
        (1, 2, 0.92),
        (2, 3, 0.91)
    ]

    result = analyze_graph(
        nodes,
        edges
    )

    removed = {
        p["document_id"]
        for p in result["proposals"]
    }

    assert removed == {"doc_2"}

    assert "doc_3" not in removed


def test_multiple_validation_matches():

    nodes = {
        1: document(1, "val"),
        2: document(2, "val"),
        3: document(3, "train")
    }

    edges = [
        (1, 3, 0.88),
        (2, 3, 0.98)
    ]

    result = analyze_graph(
        nodes,
        edges
    )

    assert len(result["proposals"]) == 1

    assert (
        result["proposals"][0]["matched_to"]
        == "doc_2"
    )

    assert (
        result["statistics"][
            "unique_cross_split_training_documents"
        ] == 1
    )


def test_cross_split_review():

    nodes = {
        1: document(1, "val"),
        2: document(2, "train")
    }

    result = analyze_graph(
        nodes,
        [(1, 2, 0.78)]
    )

    assert len(result["cross_split_edges"]) == 1

    assert len(result["review_edges"]) == 1

    assert result["proposals"] == []


def test_empty_graph():

    result = analyze_graph(
        {},
        []
    )

    assert result["clusters"] == []

    assert result["proposals"] == []

    assert (
        result["statistics"]["largest_cluster"]
        == 0
    )


def test_deterministic_resolution():

    nodes = {
        1: document(1),
        2: document(2),
        3: document(3)
    }

    edges = [
        (1, 2, 0.90),
        (1, 3, 0.92),
        (2, 3, 0.91)
    ]

    first = analyze_graph(nodes, edges)

    second = analyze_graph(nodes, edges)

    assert first == second