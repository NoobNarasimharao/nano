from dataclasses import dataclass, asdict


@dataclass
class NanoConfig:

    vocab_size: int = 32768
    dim: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    hidden_dim: int = 1536
    max_seq_len: int = 512

    dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_embeddings: bool = True

    def __post_init__(self):

        assert self.dim % self.n_heads == 0

        assert self.n_heads % self.n_kv_heads == 0

        assert self.head_dim % 2 == 0

    @property
    def head_dim(self):

        return self.dim // self.n_heads

    def to_dict(self):

        return asdict(self)

    @classmethod
    def micro(cls, vocab_size=32768):

        return cls(
            vocab_size=vocab_size,
            dim=256,
            n_layers=6,
            n_heads=4,
            n_kv_heads=2,
            hidden_dim=768,
            max_seq_len=256
        )

    @classmethod
    def base(cls, vocab_size=32768):

        return cls(
            vocab_size=vocab_size,
            dim=512,
            n_layers=8,
            n_heads=8,
            n_kv_heads=4,
            hidden_dim=1536,
            max_seq_len=512
        )