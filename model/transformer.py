import torch.nn as nn

from model.rmsnorm import RMSNorm

from model.attention import (
    GroupedQueryAttention
)

from model.swiglu import SwiGLU


class TransformerBlock(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.attention_norm = RMSNorm(
            config.dim,
            config.norm_eps
        )

        self.ffn_norm = RMSNorm(
            config.dim,
            config.norm_eps
        )

        self.attention = (
            GroupedQueryAttention(config)
        )

        self.ffn = SwiGLU(config)

        self.dropout = nn.Dropout(
            config.dropout
        )

    def forward(self, x):

        attention_output = self.attention(
            self.attention_norm(x)
        )

        x = x + self.dropout(
            attention_output
        )

        ffn_output = self.ffn(
            self.ffn_norm(x)
        )

        x = x + self.dropout(
            ffn_output
        )

        return x