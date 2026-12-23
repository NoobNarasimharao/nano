import heapq
import time
import psutil
import os

from collections import Counter, defaultdict
from tqdm import tqdm


class OptimizedBPETrainer:

    def __init__(self, first_token_id=263):

        self.first_token_id = first_token_id
        self.merges = []

        self.words = {}
        self.weights = {}

        self.pair_counts = Counter()
        self.pair_index = defaultdict(set)

        self.heap = []

    @staticmethod
    def get_pairs(sequence):

        return Counter(
            zip(sequence, sequence[1:])
        )

    @staticmethod
    def merge_sequence(sequence, pair, token_id):

        result = []
        i = 0

        while i < len(sequence):

            if (
                i + 1 < len(sequence)
                and sequence[i] == pair[0]
                and sequence[i + 1] == pair[1]
            ):

                result.append(token_id)
                i += 2

            else:

                result.append(sequence[i])
                i += 1

        return tuple(result)

    def initialize(self, frequencies):

        print("Building pair frequencies...")

        for word_id, (sequence, weight) in enumerate(
            tqdm(
                frequencies.items(),
                desc="Indexing"
            )
        ):

            if len(sequence) < 2:
                continue

            self.words[word_id] = sequence
            self.weights[word_id] = weight

            for pair, count in self.get_pairs(
                sequence
            ).items():

                self.pair_counts[pair] += (
                    count * weight
                )

                self.pair_index[pair].add(word_id)

        self.rebuild_heap()

        print("Indexed sequences:", len(self.words))
        print("Unique pairs:", len(self.pair_counts))

    def rebuild_heap(self):

        self.heap = [
            (-count, pair)
            for pair, count in self.pair_counts.items()
            if count > 0
        ]

        heapq.heapify(self.heap)

    def best_pair(self):

        while self.heap:

            negative_count, pair = heapq.heappop(
                self.heap
            )

            count = -negative_count

            if self.pair_counts.get(pair, 0) == count:

                return pair, count

        return None, 0

    def apply_merge(self, pair, token_id):

        affected = list(
            self.pair_index.get(pair, ())
        )

        changed_pairs = set()

        for word_id in affected:

            old_sequence = self.words[word_id]
            weight = self.weights[word_id]

            old_pairs = self.get_pairs(old_sequence)

            new_sequence = self.merge_sequence(
                old_sequence,
                pair,
                token_id
            )

            new_pairs = self.get_pairs(new_sequence)

            all_pairs = (
                old_pairs.keys() | new_pairs.keys()
            )

            for current_pair in all_pairs:

                old_count = old_pairs.get(
                    current_pair, 0
                )

                new_count = new_pairs.get(
                    current_pair, 0
                )

                delta = (
                    new_count - old_count
                ) * weight

                if delta:

                    self.pair_counts[
                        current_pair
                    ] += delta

                    changed_pairs.add(current_pair)

                if old_count and not new_count:

                    members = self.pair_index[
                        current_pair
                    ]

                    members.discard(word_id)

                    if not members:
                        del self.pair_index[
                            current_pair
                        ]

                elif new_count and not old_count:

                    self.pair_index[
                        current_pair
                    ].add(word_id)

            self.words[word_id] = new_sequence

        for changed_pair in changed_pairs:

            count = self.pair_counts.get(
                changed_pair, 0
            )

            if count > 0:

                heapq.heappush(
                    self.heap,
                    (-count, changed_pair)
                )

            else:

                self.pair_counts.pop(
                    changed_pair, None
                )

        # Remove stale heap entries periodically.

        if len(self.heap) > (
            3 * len(self.pair_counts) + 10000
        ):

            self.rebuild_heap()

    def train(
        self,
        frequencies,
        vocab_size=32768,
        min_frequency=2
    ):

        if vocab_size < self.first_token_id:
            raise ValueError("Vocabulary too small")

        if min_frequency < 1:
            raise ValueError("Invalid minimum frequency")

        self.merges.clear()
        self.words.clear()
        self.weights.clear()
        self.pair_counts.clear()
        self.pair_index.clear()
        self.heap.clear()

        start = time.perf_counter()

        process = psutil.Process(os.getpid())

        self.initialize(frequencies)

        total_merges = (
            vocab_size - self.first_token_id
        )

        progress = tqdm(
            total=total_merges,
            desc="Training BPE"
        )

        try:

            for i in range(total_merges):

                pair, count = self.best_pair()

                if pair is None:
                    break

                if count < min_frequency:
                    break

                token_id = self.first_token_id + i

                self.apply_merge(pair, token_id)

                self.merges.append(
                    (pair[0], pair[1], token_id)
                )

                progress.update(1)

                if (i + 1) % 100 == 0:

                    ram_mb = (
                        process.memory_info().rss
                        / 1024**2
                    )

                    progress.set_postfix(
                        frequency=count,
                        pairs=len(self.pair_counts),
                        ram_mb=round(ram_mb, 1)
                    )

        finally:

            progress.close()

        elapsed = time.perf_counter() - start

        print("\nBPE TRAINING COMPLETE")

        print("Learned merges:", len(self.merges))

        print(
            "Vocabulary size:",
            self.first_token_id + len(self.merges)
        )

        print(
            "Training seconds:",
            round(elapsed, 2)
        )

        return list(self.merges)