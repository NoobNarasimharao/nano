import argparse
import os
import time
import threading
import json

import psutil

from pathlib import Path

from tokenizer.bpe import NanoTokenizer
from tokenizer.normalization import normalize_text


class MemoryMonitor:

    def __init__(self):

        self.process = psutil.Process(
            os.getpid()
        )

        self.peak = 0
        self.stop_event = threading.Event()
        self.thread = None

    def monitor(self):

        while not self.stop_event.is_set():

            current = (
                self.process.memory_info().rss
            )

            self.peak = max(
                self.peak,
                current
            )

            self.stop_event.wait(0.1)

    def start(self):

        self.peak = self.process.memory_info().rss

        self.stop_event.clear()

        self.thread = threading.Thread(
            target=self.monitor,
            daemon=True
        )

        self.thread.start()

    def stop(self):

        self.peak = max(
            self.peak,
            self.process.memory_info().rss
        )

        self.stop_event.set()

        if self.thread:
            self.thread.join()

        return self.peak / 1024**2


def read_dataset(location, max_mb=None):

    location = Path(location)

    if location.is_file():

        files = [location]

    elif location.is_dir():

        files = sorted(
            location.rglob("*.txt")
        )

    else:

        raise FileNotFoundError(location)

    if not files:

        raise FileNotFoundError(
            f"No text files found in {location}"
        )

    max_bytes = (
        int(max_mb * 1024**2)
        if max_mb is not None
        else None
    )

    total_bytes = 0

    for path in files:

        print("Reading:", path)

        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                size = len(
                    line.encode("utf-8")
                )

                if (
                    max_bytes is not None
                    and total_bytes + size > max_bytes
                ):

                    print(
                        "Corpus limit reached:",
                        round(
                            total_bytes / 1024**2,
                            3
                        ),
                        "MiB"
                    )

                    return

                total_bytes += size

                yield line

    print(
        "Corpus size:",
        round(total_bytes / 1024**2, 3),
        "MiB"
    )


def evaluate(tokenizer):

    examples = {

        "English":
            "Hello, my name is Nano.",

        "English Long":
            "Artificial intelligence is transforming "
            "the way humans interact with computers.",

        "Telugu":
            "నమస్కారం, నా పేరు నానో.",

        "Telugu Long":
            "కృత్రిమ మేధస్సు అనేది కంప్యూటర్ "
            "సైన్స్‌లో ఒక ముఖ్యమైన విభాగం.",

        "Mixed":
            "Python ఎలా నేర్చుకోవాలి?",

        "Romanized Telugu":
            "Nuvvu ela unnav?",

        "Programming":
            "def add(a, b):\n    return a + b",

        "Mathematics":
            "If x + 5 = 10, then x = 5.",

        "Unicode":
            "Hello 🌍 తెలుగు 日本語",

        "Whitespace":
            "Hello  world\n\tNano",

        "Numbers":
            "1234567890 3.14159265",

        "Symbols":
            "!@#$%^&*()_+-=[]{};:,.<>/?"
    }

    results = {}

    for category, text in examples.items():

        normalized = normalize_text(text)

        start = time.perf_counter()

        tokens = tokenizer.encode(text)

        elapsed = time.perf_counter() - start

        decoded = tokenizer.decode(tokens)

        original_bytes = len(
            normalized.encode("utf-8")
        )

        correct = normalized == decoded

        results[category] = {

            "tokens": len(tokens),

            "bytes": original_bytes,

            "bytes_per_token": round(
                original_bytes / max(len(tokens), 1),
                3
            ),

            "characters_per_token": round(
                len(normalized) / max(len(tokens), 1),
                3
            ),

            "encoding_ms": round(
                elapsed * 1000,
                3
            ),

            "roundtrip_correct": correct
        }

        print("\n" + "=" * 50)

        print("Category:", category)
        print("Text:", text)
        print("Tokens:", tokens)
        print("Token count:", len(tokens))
        print("Decoded:", decoded)
        print("Roundtrip:", correct)

        if not correct:

            raise RuntimeError(
                f"Roundtrip failed: {category}"
            )

    return results


def main():

    parser = argparse.ArgumentParser(
        description="Nano custom BPE tokenizer trainer"
    )

    parser.add_argument(
        "--data",
        default=(
            "datasets/processed/tokenizer_corpus.txt"
        )
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32768
    )

    parser.add_argument(
        "--output",
        default=(
            "artifacts/tokenizer/tokenizer.json"
        )
    )

    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2
    )

    parser.add_argument(
        "--max-mb",
        type=float,
        default=None
    )

    args = parser.parse_args()

    if args.max_mb is not None and args.max_mb <= 0:

        parser.error(
            "--max-mb must be positive"
        )

    if args.min_frequency < 1:

        parser.error(
            "--min-frequency must be positive"
        )

    if args.vocab_size < 263:

        parser.error(
            "--vocab-size must be >= 263"
        )

    tokenizer = NanoTokenizer()

    monitor = MemoryMonitor()

    print("=" * 60)
    print("NANO TOKENIZER TRAINING")
    print("=" * 60)

    print("Corpus:", args.data)
    print("Target vocabulary:", args.vocab_size)
    print("Minimum frequency:", args.min_frequency)
    print("Corpus limit MiB:", args.max_mb)

    print(
        "Available RAM MiB:",
        round(
            psutil.virtual_memory().available
            / 1024**2,
            2
        )
    )

    start = time.perf_counter()

    monitor.start()

    try:

        tokenizer.train(
            texts=read_dataset(
                args.data,
                args.max_mb
            ),

            vocab_size=args.vocab_size,

            min_frequency=args.min_frequency
        )

    finally:

        peak_ram = monitor.stop()

    elapsed = time.perf_counter() - start

    tokenizer.save(args.output)

    original_merges = dict(tokenizer.merges)

    original_vocab_size = tokenizer.vocab_size

    tokenizer = NanoTokenizer.load(
        args.output
    )

    if tokenizer.merges != original_merges:

        raise RuntimeError(
            "Tokenizer serialization mismatch"
        )

    if tokenizer.vocab_size != original_vocab_size:

        raise RuntimeError(
            "Vocabulary size mismatch"
        )

    print("Serialization verification: PASSED")

    results = evaluate(tokenizer)

    report = {

        "target_vocabulary": args.vocab_size,

        "actual_vocabulary": tokenizer.vocab_size,

        "target_reached": (
            tokenizer.vocab_size == args.vocab_size
        ),

        "learned_merges": len(
            tokenizer.merges
        ),

        "corpus_limit_mib": args.max_mb,

        "training_seconds": round(
            elapsed, 2
        ),

        "peak_process_ram_mib": round(
            peak_ram, 2
        ),

        "tokenizer_file_mib": round(
            Path(args.output).stat().st_size
            / 1024**2,
            3
        ),

        "serialization_passed": True,

        "all_roundtrips_passed": all(
            result["roundtrip_correct"]
            for result in results.values()
        ),

        "evaluation": results
    }

    report_path = Path(
        args.output
    ).with_suffix(".report.json")

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 60)
    print("TRAINING REPORT")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nReport saved:", report_path)


if __name__ == "__main__":

    main()