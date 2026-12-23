import torch
import pytest

from model.config import NanoConfig
from model.nanolm import NanoLM
from model.rmsnorm import RMSNorm
from model.rope import RotaryEmbedding

from model.attention import (
    GroupedQueryAttention
)


@pytest.fixture
def config():

    return NanoConfig(
        vocab_size=512,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=192,
        max_seq_len=64
    )


def test_rmsnorm():

    norm = RMSNorm(64)

    x = torch.randn(2, 16, 64)

    output = norm(x)

    assert output.shape == x.shape

    assert torch.isfinite(output).all()


def test_rope():

    rope = RotaryEmbedding(
        head_dim=16,
        max_seq_len=64
    )

    x = torch.randn(2, 4, 16, 16)

    output = rope(x)

    assert output.shape == x.shape

    assert torch.allclose(
        x.norm(dim=-1),
        output.norm(dim=-1),
        atol=1e-5
    )


def test_attention(config):

    attention = GroupedQueryAttention(
        config
    )

    x = torch.randn(2, 16, config.dim)

    output = attention(x)

    assert output.shape == x.shape


def test_manual_attention(config):

    attention = GroupedQueryAttention(
        config
    ).eval()

    x = torch.randn(2, 16, config.dim)

    with torch.no_grad():

        manual = attention(
            x,
            manual=True
        )

        optimized = attention(
            x,
            manual=False
        )

    assert torch.allclose(
        manual,
        optimized,
        atol=1e-5,
        rtol=1e-4
    )


def test_forward(config):

    model = NanoLM(config)

    x = torch.randint(
        0,
        config.vocab_size,
        (2, 16)
    )

    logits, loss = model(x)

    assert logits.shape == (
        2,
        16,
        config.vocab_size
    )

    assert loss is None


def test_backward(config):

    model = NanoLM(config)

    tokens = torch.randint(
        0,
        config.vocab_size,
        (2, 17)
    )

    x = tokens[:, :-1]
    y = tokens[:, 1:]

    _, loss = model(x, y)

    assert torch.isfinite(loss)

    loss.backward()

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()


def test_causal_mask(config):

    model = NanoLM(config).eval()

    x1 = torch.randint(
        0,
        config.vocab_size,
        (1, 16)
    )

    x2 = x1.clone()

    x2[:, 8:] = (
        x2[:, 8:] + 1
    ) % config.vocab_size

    with torch.no_grad():

        logits1, _ = model(x1)
        logits2, _ = model(x2)

    assert torch.allclose(
        logits1[:, :8],
        logits2[:, :8],
        atol=1e-5,
        rtol=1e-4
    )


def test_weight_tying(config):

    model = NanoLM(config)

    assert (
        model.embedding.weight
        is model.lm_head.weight
    )


def test_generation(config):

    model = NanoLM(config)

    x = torch.randint(
        0,
        config.vocab_size,
        (1, 5)
    )

    output = model.generate(
        x,
        max_new_tokens=10
    )

    assert output.shape == (1, 15)

    assert torch.equal(
        output[:, :5],
        x
    )


def test_context_limit(config):

    model = NanoLM(config)

    x = torch.randint(
        0,
        config.vocab_size,
        (1, 65)
    )

    with pytest.raises(ValueError):

        model(x)