"""CPU-friendly sequence GRU controller baseline."""

from __future__ import annotations

import torch
from torch import nn


class SequenceGRUController(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        head_dims: dict[str, int],
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        gru_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=gru_dropout,
            batch_first=True,
        )
        self.heads = nn.ModuleDict(
            {
                head_name: nn.Linear(hidden_dim, output_dim)
                for head_name, output_dim in head_dims.items()
            }
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded, _ = self.encoder(features)
        return {
            head_name: head(encoded)
            for head_name, head in self.heads.items()
        }
