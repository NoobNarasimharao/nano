from collections import Counter

from tokenizer.optimized_bpe import (
    OptimizedBPETrainer
)


def reference_bpe(frequencies, vocab_size):

    words = dict(frequencies)
    merges = []

    for token_id in range(263, vocab_size):

        counts = Counter()

        for sequence, weight in words.items():

            for pair in zip(
                sequence, sequence[1:]
            ):

                counts[pair] += weight

        if not counts:
            break

        pair = min(
            counts,
            key=lambda p: (-counts[p], p)
        )

        if counts[pair] < 2:
            break

        updated = Counter()

        for sequence, weight in words.items():

            merged = (
                OptimizedBPETrainer.merge_sequence(
                    sequence,
                    pair,
                    token_id
                )
            )

            updated[merged] += weight

        words = updated

        merges.append(
            (pair[0], pair[1], token_id)
        )

    return merges


def test_merge_sequence():

    result = OptimizedBPETrainer.merge_sequence(
        (1, 2, 1, 2),
        (1, 2),
        263
    )

    assert result == (263, 263)


def test_overlapping_pairs():

    result = OptimizedBPETrainer.merge_sequence(
        (1, 1, 1),
        (1, 1),
        263
    )

    assert result == (263, 1)


def test_reference_equivalence():

    frequencies = Counter({
        tuple(b"hello"): 100,
        tuple(b"help"): 50,
        tuple(b"world"): 80,
        tuple(b"hello world"): 20,
        tuple("తెలుగు".encode("utf-8")): 100,
        tuple("నమస్కారం".encode("utf-8")): 80
    })

    trainer = OptimizedBPETrainer()

    optimized = trainer.train(
        frequencies,
        vocab_size=320
    )

    reference = reference_bpe(
        frequencies,
        vocab_size=320
    )

    assert optimized == reference


def test_empty_corpus():

    trainer = OptimizedBPETrainer()

    assert trainer.train(
        Counter(),
        vocab_size=300
    ) == []


def test_deterministic():

    frequencies = Counter({
        tuple(b"banana"): 100,
        tuple(b"apple"): 100,
        tuple(b"orange"): 100
    })

    first = OptimizedBPETrainer().train(
        frequencies,
        vocab_size=300
    )

    second = OptimizedBPETrainer().train(
        frequencies,
        vocab_size=300
    )

    assert first == second


def test_incremental_counts():

    frequencies = Counter({
        (1, 2, 1, 2): 10,
        (1, 1, 1): 5,
        (2, 3, 1): 7
    })

    trainer = OptimizedBPETrainer()

    trainer.initialize(frequencies)

    for token_id in range(263, 275):

        pair, count = trainer.best_pair()

        if pair is None:
            break

        trainer.apply_merge(pair, token_id)

        expected = Counter()

        for word_id, sequence in (
            trainer.words.items()
        ):

            weight = trainer.weights[word_id]

            for p in zip(
                sequence, sequence[1:]
            ):

                expected[p] += weight

        assert trainer.pair_counts == expected