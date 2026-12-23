import argparse
import hashlib
import json
from pathlib import Path

from model.config import NanoConfig
from tokenizer.bpe import NanoTokenizer


TOKENIZER_PATH = Path(
    "artifacts/tokenizer/tokenizer.json"
)

CANDIDATE_PATH = Path(
    "artifacts/tokenizer/tokenizer_v3.json"
)

MANIFEST_PATH = Path(
    "artifacts/tokenizer/manifest.json"
)

EXPECTED_VOCAB_SIZE = 40960

EXPECTED_SPECIAL_TOKENS = {
    "<|pad|>": 256,
    "<|bos|>": 257,
    "<|eos|>": 258,
    "<|system|>": 259,
    "<|user|>": 260,
    "<|assistant|>": 261,
    "<|end|>": 262,
}


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def validate_tokenizer(tokenizer):

    if tokenizer.vocab_size != EXPECTED_VOCAB_SIZE:

        raise ValueError(
            f"Unexpected vocabulary size: "
            f"{tokenizer.vocab_size}"
        )

    if tokenizer.special_tokens != EXPECTED_SPECIAL_TOKENS:

        raise ValueError(
            "Special token mapping mismatch."
        )

    token_ids = (
        set(tokenizer.vocab.keys())
        | set(tokenizer.special_tokens.values())
    )

    expected_ids = set(
        range(EXPECTED_VOCAB_SIZE)
    )

    if token_ids != expected_ids:

        raise ValueError(
            "Vocabulary contains missing or invalid IDs."
        )

    if max(token_ids) > 65535:

        raise ValueError(
            "Vocabulary exceeds uint16 capacity."
        )

    return True


def validate_model(vocab_size):

    configs = {
        "default": NanoConfig(),
        "base": NanoConfig.base(),
        "micro": NanoConfig.micro(),
    }

    for name, config in configs.items():

        if config.vocab_size != vocab_size:

            raise ValueError(
                f"{name} model vocabulary mismatch: "
                f"{config.vocab_size} != {vocab_size}"
            )

    return True


def build_manifest():

    if not TOKENIZER_PATH.is_file():

        raise FileNotFoundError(TOKENIZER_PATH)

    if not CANDIDATE_PATH.is_file():

        raise FileNotFoundError(CANDIDATE_PATH)

    tokenizer_hash = sha256_file(
        TOKENIZER_PATH
    )

    candidate_hash = sha256_file(
        CANDIDATE_PATH
    )

    if tokenizer_hash != candidate_hash:

        raise ValueError(
            "Active tokenizer differs from V3."
        )

    tokenizer = NanoTokenizer.load(
        TOKENIZER_PATH
    )

    validate_tokenizer(tokenizer)

    validate_model(
        tokenizer.vocab_size
    )

    return {
        "project": "Nano",
        "manifest_version": "1.0",
        "tokenizer_version": "3.0",
        "algorithm": "custom_byte_bpe",
        "tokenizer_path": TOKENIZER_PATH.as_posix(),
        "candidate_path": CANDIDATE_PATH.as_posix(),
        "sha256": tokenizer_hash,
        "vocab_size": tokenizer.vocab_size,
        "learned_merges": len(tokenizer.merges),
        "special_tokens": tokenizer.special_tokens,
        "minimum_token_id": 0,
        "maximum_token_id": tokenizer.vocab_size - 1,
        "binary_dtype": "uint16",
        "byte_order": "little",
        "bytes_per_token": 2,
        "model_compatibility": True,
        "frozen": True,
    }


def freeze():

    manifest = build_manifest()

    if MANIFEST_PATH.exists():

        with open(
            MANIFEST_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            existing = json.load(file)

        if existing != manifest:

            raise RuntimeError(
                "Existing manifest differs. "
                "Refusing to overwrite frozen tokenizer."
            )

        print("Tokenizer is already frozen.")

        return manifest

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = MANIFEST_PATH.with_suffix(
        ".json.tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False
        )

        file.write("\n")

    temporary_path.replace(MANIFEST_PATH)

    print("Tokenizer manifest created.")

    return manifest


def verify():

    if not MANIFEST_PATH.is_file():

        raise FileNotFoundError(
            "Frozen tokenizer manifest not found."
        )

    with open(
        MANIFEST_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    current = build_manifest()

    if manifest != current:

        raise RuntimeError(
            "Frozen tokenizer integrity check failed."
        )

    return manifest


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--verify",
        action="store_true"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("NANO TOKENIZER FREEZE")
    print("=" * 60)

    if args.verify:

        manifest = verify()

    else:

        manifest = freeze()

    print(
        json.dumps(
            manifest,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nVocabulary validation: PASSED")
    print("Special token validation: PASSED")
    print("SHA256 verification: PASSED")
    print("Model compatibility: PASSED")
    print("uint16 compatibility: PASSED")

    print("\nTOKENIZER FREEZE VERIFIED")


if __name__ == "__main__":

    main()