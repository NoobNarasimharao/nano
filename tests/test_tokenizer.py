import pytest

from tokenizer.bpe import NanoTokenizer

from tokenizer.normalization import (
    normalize_text
)


@pytest.fixture
def tokenizer():

    tokenizer = NanoTokenizer()

    corpus = [

        "Hello world. Hello Nano.",

        "నమస్కారం ప్రపంచం.",

        "నా పేరు నానో.",

        "తెలుగు మరియు English.",

        "Python ఎలా నేర్చుకోవాలి?"

    ] * 20

    tokenizer.train(
        corpus,
        vocab_size=512
    )

    return tokenizer


@pytest.mark.parametrize(
    "text",
    [
        "Hello Nano",
        "నమస్కారం నానో",
        "తెలుగు English",
        "Nuvvu ela unnav?",
        "123456789",
        "def add(a, b):\n    return a+b",
        "Hello 🌍",
        "こんにちは",
        "",
        "  Multiple   spaces  ",
        "\tHello\nWorld"
    ]
)
def test_roundtrip(tokenizer, text):

    tokens = tokenizer.encode(text)

    decoded = tokenizer.decode(tokens)

    assert decoded == normalize_text(text)


def test_special_tokens(tokenizer):

    tokens = tokenizer.encode(
        "Hello",
        add_bos=True,
        add_eos=True
    )

    assert tokens[0] == 257
    assert tokens[-1] == 258

    assert tokenizer.decode(tokens) == "Hello"


def test_save_load(tokenizer, tmp_path):

    path = tmp_path / "tokenizer.json"

    tokenizer.save(path)

    loaded = NanoTokenizer.load(path)

    text = "Hello నానో"

    assert (
        tokenizer.encode(text)
        == loaded.encode(text)
    )


def test_unknown_token(tokenizer):

    with pytest.raises(ValueError):

        tokenizer.decode([999999])


def test_vocab_size(tokenizer):

    assert tokenizer.vocab_size <= 512


def test_empty_corpus():

    tokenizer = NanoTokenizer()

    with pytest.raises(ValueError):

        tokenizer.train(
            [],
            vocab_size=512
        )