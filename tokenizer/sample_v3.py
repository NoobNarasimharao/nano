from pathlib import Path

from tokenizer import sample_multilingual as sampler


sampler.OUTPUT = Path(
    "datasets/processed/tokenizer_corpus_v3.txt"
)

sampler.REPORT = Path(
    "datasets/reports/tokenizer_sampling_v3.json"
)

sampler.ALLOCATIONS = [
    ("english_train.jsonl", "english", 12),

    ("native_telugu_train.jsonl", "telugu", 8),

    ("native_telugu_train.jsonl", "telugu_indiccorp", 5),

    ("tinglish_train.jsonl", "synthetic_tinglish", 3),

    ("tinglish_train.jsonl", "indictalk_romanized", 7),

    ("native_mixed_train.jsonl", "indictalk_native_mixed", 5),

    ("programming_train.jsonl", "programming", 5),

    ("mathematics_train.jsonl", "mathematics", 5)
]


if __name__ == "__main__":

    sampler.build(seed=42)