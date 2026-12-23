import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import regex
from tqdm import tqdm

from tokenizer.normalization import normalize_text
from tokenizer.optimized_bpe import OptimizedBPETrainer


class NanoTokenizer:

    SPECIAL_TOKENS = {
        "<|pad|>": 256,
        "<|bos|>": 257,
        "<|eos|>": 258,
        "<|system|>": 259,
        "<|user|>": 260,
        "<|assistant|>": 261,
        "<|end|>": 262,
    }

    PATTERN = regex.compile(
        r"\p{L}[\p{L}\p{M}]*"
        r"|\p{N}{1,3}"
        r"|[^\s\p{L}\p{M}\p{N}]+"
        r"|\s+"
        r"|\p{M}+"
    )

    def __init__(self):

        self.merges = {}

        self.vocab = {
            i: bytes([i])
            for i in range(256)
        }

        self.special_tokens = dict(
            self.SPECIAL_TOKENS
        )

    @property
    def vocab_size(self):

        return len(self.vocab) + len(
            self.special_tokens
        )

    @staticmethod
    def get_pairs(ids):

        return Counter(
            zip(ids, ids[1:])
        )

    @staticmethod
    def merge_pair(ids, pair, new_id):

        result = []
        i = 0

        while i < len(ids):

            if (
                i + 1 < len(ids)
                and ids[i] == pair[0]
                and ids[i + 1] == pair[1]
            ):

                result.append(new_id)
                i += 2

            else:

                result.append(ids[i])
                i += 1

        return result

    def pretokenize(self, text):

        text = normalize_text(text)

        return self.PATTERN.findall(text)

    def train(
        self,
        texts,
        vocab_size=32768,
        min_frequency=2
    ):

        base_size = 256 + len(
            self.special_tokens
        )

        if vocab_size < base_size:

            raise ValueError(
                f"Vocabulary must be >= {base_size}"
            )

        if min_frequency < 1:

            raise ValueError(
                "Minimum frequency must be positive"
            )

        self.encode_chunk.cache_clear()

        self.merges = {}

        self.vocab = {
            i: bytes([i])
            for i in range(256)
        }

        corpus = Counter()

        print("Preparing training corpus...")

        for text in tqdm(
            texts,
            desc="Reading corpus",
            unit="line"
        ):

            normalized = normalize_text(text)

            for match in self.PATTERN.finditer(
                normalized
            ):

                ids = tuple(
                    match.group().encode("utf-8")
                )

                if ids:
                    corpus[ids] += 1

        if not corpus:

            raise ValueError(
                "Training corpus is empty."
            )

        print("Unique chunks:", len(corpus))
        print("Target vocabulary:", vocab_size)

        trainer = OptimizedBPETrainer(
            first_token_id=base_size
        )

        merges = trainer.train(
            frequencies=corpus,
            vocab_size=vocab_size,
            min_frequency=min_frequency
        )

        del trainer
        del corpus

        for a, b, token_id in merges:

            self.merges[(a, b)] = token_id

            self.vocab[token_id] = (
                self.vocab[a] + self.vocab[b]
            )

        print(
            "Training completed. Vocabulary:",
            self.vocab_size
        )

    @lru_cache(maxsize=32768)
    def encode_chunk(self, chunk):

        ids = list(
            chunk.encode("utf-8")
        )

        while len(ids) >= 2:

            best_pair = None
            best_rank = float("inf")

            for pair in zip(ids, ids[1:]):

                rank = self.merges.get(pair)

                if (
                    rank is not None
                    and rank < best_rank
                ):

                    best_pair = pair
                    best_rank = rank

            if best_pair is None:
                break

            ids = self.merge_pair(
                ids,
                best_pair,
                best_rank
            )

        return tuple(ids)

    def encode(
        self,
        text,
        add_bos=False,
        add_eos=False
    ):

        tokens = []

        if add_bos:

            tokens.append(
                self.special_tokens["<|bos|>"]
            )

        for chunk in self.pretokenize(text):

            tokens.extend(
                self.encode_chunk(chunk)
            )

        if add_eos:

            tokens.append(
                self.special_tokens["<|eos|>"]
            )

        return tokens

    def decode(
        self,
        tokens,
        skip_special_tokens=True
    ):

        special_ids = {
            value: key
            for key, value
            in self.special_tokens.items()
        }

        output = bytearray()

        for token in tokens:

            token = int(token)

            if token in special_ids:

                if not skip_special_tokens:

                    output.extend(
                        special_ids[token].encode(
                            "utf-8"
                        )
                    )

            elif token in self.vocab:

                output.extend(
                    self.vocab[token]
                )

            else:

                raise ValueError(
                    f"Unknown token ID: {token}"
                )

        return output.decode(
            "utf-8",
            errors="replace"
        )

    def save(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "version": "1.0",
            "special_tokens": self.special_tokens,
            "merges": [
                [a, b, token_id]
                for (a, b), token_id
                in self.merges.items()
            ]
        }

        temporary = path.with_suffix(
            path.suffix + ".tmp"
        )

        with temporary.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary.replace(path)

        print("Tokenizer saved:", path)

    @classmethod
    def load(cls, path):

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if data.get("version") != "1.0":

            raise ValueError(
                "Unsupported tokenizer version"
            )

        tokenizer = cls()

        if (
            data["special_tokens"]
            != cls.SPECIAL_TOKENS
        ):

            raise ValueError(
                "Incompatible special token IDs"
            )

        tokenizer.special_tokens = dict(
            data["special_tokens"]
        )

        next_id = 256 + len(
            tokenizer.special_tokens
        )

        for a, b, token_id in data["merges"]:

            if token_id != next_id:

                raise ValueError(
                    "Invalid merge token order"
                )

            if (
                a not in tokenizer.vocab
                or b not in tokenizer.vocab
            ):

                raise ValueError(
                    "Invalid merge dependency"
                )

            if (a, b) in tokenizer.merges:

                raise ValueError(
                    "Duplicate merge pair"
                )

            tokenizer.merges[(a, b)] = token_id

            tokenizer.vocab[token_id] = (
                tokenizer.vocab[a]
                + tokenizer.vocab[b]
            )

            next_id += 1

        return tokenizer