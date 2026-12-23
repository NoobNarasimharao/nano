import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.gate_proj = nn.Linear(
            config.dim,
            config.hidden_dim,
            bias=False
        )

        self.up_proj = nn.Linear(
            config.dim,
            config.hidden_dim,
            bias=False
        )

        self.down_proj = nn.Linear(
            config.hidden_dim,
            config.dim,
            bias=False
        )

    def forward(self, x):

        gate = F.silu(
            self.gate_proj(x)
        )

        up = self.up_proj(x)

        return self.down_proj(
            gate * up
        )