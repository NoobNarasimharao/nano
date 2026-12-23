import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.rope import RotaryEmbedding


class GroupedQueryAttention(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim

        self.groups = (
            self.n_heads // self.n_kv_heads
        )

        self.dropout = config.dropout

        self.q_proj = nn.Linear(
            config.dim,
            self.n_heads * self.head_dim,
            bias=False
        )

        self.k_proj = nn.Linear(
            config.dim,
            self.n_kv_heads * self.head_dim,
            bias=False
        )

        self.v_proj = nn.Linear(
            config.dim,
            self.n_kv_heads * self.head_dim,
            bias=False
        )

        self.o_proj = nn.Linear(
            config.dim,
            config.dim,
            bias=False
        )

        self.rope = RotaryEmbedding(
            head_dim=self.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta
        )

    def manual_attention(self, q, k, v):

        seq_len = q.size(-2)

        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                device=q.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        scores = scores.masked_fill(
            mask,
            float("-inf")
        )

        weights = F.softmax(
            scores.float(),
            dim=-1
        ).to(q.dtype)

        weights = F.dropout(
            weights,
            p=self.dropout,
            training=self.training
        )

        return weights @ v

    def forward(self, x, manual=False):

        batch, seq_len, _ = x.shape

        q = self.q_proj(x).view(
            batch,
            seq_len,
            self.n_heads,
            self.head_dim
        ).transpose(1, 2)

        k = self.k_proj(x).view(
            batch,
            seq_len,
            self.n_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        v = self.v_proj(x).view(
            batch,
            seq_len,
            self.n_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        q = self.rope(q)
        k = self.rope(k)

        k = k.repeat_interleave(
            self.groups,
            dim=1
        )

        v = v.repeat_interleave(
            self.groups,
            dim=1
        )

        if manual:

            output = self.manual_attention(
                q, k, v
            )

        else:

            output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                dropout_p=(
                    self.dropout
                    if self.training
                    else 0.0
                )
            )

        output = output.transpose(
            1, 2
        ).contiguous()

        output = output.view(
            batch,
            seq_len,
            self.n_heads * self.head_dim
        )

        return self.o_proj(output)