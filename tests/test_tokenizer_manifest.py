import hashlib
import json

import pytest

from tokenizer.bpe import NanoTokenizer

from tokenizer.freeze import (
    TOKENIZER_PATH,
    EXPECTED_VOCAB_SIZE,
    EXPECTED_SPECIAL_TOKENS,
    sha256_file,
    validate_tokenizer,
    validate_model,
    build_manifest,
    verify,
)


@pytest.fixture(scope="module")
def tokenizer():

    return NanoTokenizer.load(
        TOKENIZER_PATH
    )


def test_sha256(tmp_path):

    path = tmp_path / "test.txt"

    path.write_bytes(b"Nano")

    expected = hashlib.sha256(
        b"Nano"
    ).hexdigest()

    assert sha256_file(path) == expected


def test_frozen_vocabulary(tokenizer):

    assert (
        tokenizer.vocab_size
        == EXPECTED_VOCAB_SIZE
    )


def test_special_tokens(tokenizer):

    assert (
        tokenizer.special_tokens
        == EXPECTED_SPECIAL_TOKENS
    )


def test_tokenizer_validation(tokenizer):

    assert validate_tokenizer(tokenizer)


def test_uint16_compatibility(tokenizer):

    ids = (
        set(tokenizer.vocab.keys())
        | set(tokenizer.special_tokens.values())
    )

    assert min(ids) == 0

    assert max(ids) <= 65535

    assert len(ids) == EXPECTED_VOCAB_SIZE


def test_model_compatibility():

    assert validate_model(
        EXPECTED_VOCAB_SIZE
    )


def test_manifest_contents():

    manifest = build_manifest()

    assert manifest["frozen"] is True

    assert manifest["vocab_size"] == 40960

    assert manifest["binary_dtype"] == "uint16"

    assert manifest["byte_order"] == "little"

    assert manifest["bytes_per_token"] == 2

    assert manifest["learned_merges"] == 40697

    assert len(manifest["sha256"]) == 64


def test_manifest_serialization():

    manifest = build_manifest()

    restored = json.loads(
        json.dumps(manifest)
    )

    assert restored == manifest


def test_manifest_verification():

    manifest = verify()

    assert manifest == build_manifest()


def test_invalid_special_tokens():

    tokenizer = NanoTokenizer.load(
        TOKENIZER_PATH
    )

    tokenizer.special_tokens["<|pad|>"] = 999

    with pytest.raises(ValueError):

        validate_tokenizer(tokenizer)