import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_dim,
        max_seq_len,
        theta=10000.0
    ):

        super().__init__()

        inv_freq = 1.0 / (
            theta ** (
                torch.arange(
                    0,
                    head_dim,
                    2,
                    dtype=torch.float32
                ) / head_dim
            )
        )

        positions = torch.arange(
            max_seq_len,
            dtype=torch.float32
        )

        frequencies = torch.outer(
            positions,
            inv_freq
        )

        self.register_buffer(
            "cos_cache",
            frequencies.cos(),
            persistent=False
        )

        self.register_buffer(
            "sin_cache",
            frequencies.sin(),
            persistent=False
        )

    def forward(self, x, offset=0):

        seq_len = x.size(-2)

        if offset + seq_len > len(self.cos_cache):

            raise ValueError(
                "Sequence exceeds RoPE cache."
            )

        cos = self.cos_cache[
            offset:offset + seq_len
        ].to(x.dtype)

        sin = self.sin_cache[
            offset:offset + seq_len
        ].to(x.dtype)

        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        rotated_even = (
            x_even * cos - x_odd * sin
        )

        rotated_odd = (
            x_even * sin + x_odd * cos
        )

        return torch.stack(
            [rotated_even, rotated_odd],
            dim=-1
        ).flatten(-2)