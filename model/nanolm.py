import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.rmsnorm import RMSNorm

from model.transformer import (
    TransformerBlock
)


class NanoLM(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.config = config

        self.embedding = nn.Embedding(
            config.vocab_size,
            config.dim
        )

        self.layers = nn.ModuleList([
            TransformerBlock(config)

            for _ in range(
                config.n_layers
            )
        ])

        self.norm = RMSNorm(
            config.dim,
            config.norm_eps
        )

        self.lm_head = nn.Linear(
            config.dim,
            config.vocab_size,
            bias=False
        )

        if config.tie_embeddings:

            self.lm_head.weight = (
                self.embedding.weight
            )

        self.apply(self.init_weights)

        for layer in self.layers:

            std = 0.02 / math.sqrt(
                2 * config.n_layers
            )

            nn.init.normal_(
                layer.attention.o_proj.weight,
                mean=0.0,
                std=std
            )

            nn.init.normal_(
                layer.ffn.down_proj.weight,
                mean=0.0,
                std=std
            )

    @staticmethod
    def init_weights(module):

        if isinstance(
            module,
            (nn.Linear, nn.Embedding)
        ):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def count_parameters(self):

        return sum(
            p.numel()

            for p in self.parameters()

            if p.requires_grad
        )

    def forward(
        self,
        input_ids,
        targets=None
    ):

        batch, seq_len = input_ids.shape

        if seq_len > self.config.max_seq_len:

            raise ValueError(
                "Input exceeds context length."
            )

        x = self.embedding(input_ids)

        for layer in self.layers:

            x = layer(x)

        x = self.norm(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.reshape(
                    -1,
                    self.config.vocab_size
                ),
                targets.reshape(-1),
                ignore_index=-100
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=100,
        temperature=0.8,
        top_k=50,
        eos_token_id=None
    ):

        if temperature <= 0:

            raise ValueError(
                "Temperature must be positive."
            )

        self.eval()

        finished = torch.zeros(
            input_ids.size(0),
            dtype=torch.bool,
            device=input_ids.device
        )

        for _ in range(max_new_tokens):

            context = input_ids[
                :,
                -self.config.max_seq_len:
            ]

            logits, _ = self(context)

            logits = (
                logits[:, -1, :] / temperature
            )

            if top_k is not None and top_k > 0:

                k = min(
                    top_k,
                    logits.size(-1)
                )

                values, _ = torch.topk(
                    logits,
                    k
                )

                logits = logits.masked_fill(
                    logits < values[:, -1:],
                    float("-inf")
                )

            probabilities = F.softmax(
                logits.float(),
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            if eos_token_id is not None:

                next_token[finished] = eos_token_id

                finished |= (
                    next_token.squeeze(-1)
                    == eos_token_id
                )

            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

            if finished.all():

                break

        return input_ids