"""Hybrid MLP-GRU controller for V2.1 experiments."""

from __future__ import annotations

import torch
from torch import nn


class HybridMLPGRUController(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        mlp_hidden_dims: list[int],
        gru_hidden_dim: int,
        head_dims: dict[str, int],
        fusion_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not mlp_hidden_dims:
            raise ValueError("mlp_hidden_dims must not be empty")

        mlp_layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in mlp_hidden_dims:
            mlp_layers.append(nn.Linear(current_dim, hidden_dim))
            mlp_layers.append(nn.ReLU())
            if dropout > 0.0:
                mlp_layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        self.mlp_branch = nn.Sequential(*mlp_layers)

        gru_dropout = dropout if num_layers > 1 else 0.0
        self.gru_branch = nn.GRU(
            input_size=input_dim,
            hidden_size=gru_hidden_dim,
            num_layers=num_layers,
            dropout=gru_dropout,
            batch_first=True,
        )

        fusion_layers: list[nn.Module] = [
            nn.Linear(current_dim + gru_hidden_dim, fusion_dim),
            nn.ReLU(),
        ]
        if dropout > 0.0:
            fusion_layers.append(nn.Dropout(dropout))
        self.fusion = nn.Sequential(*fusion_layers)
        self.heads = nn.ModuleDict(
            {
                head_name: nn.Linear(fusion_dim, output_dim)
                for head_name, output_dim in head_dims.items()
            }
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim == 2:
            features = features.unsqueeze(1)
        batch_size, sequence_length, feature_dim = features.shape
        flattened = features.reshape(batch_size * sequence_length, feature_dim)
        mlp_encoded = self.mlp_branch(flattened).reshape(batch_size, sequence_length, -1)
        gru_encoded, _ = self.gru_branch(features)
        fused = self.fusion(torch.cat([mlp_encoded, gru_encoded], dim=-1))
        return {
            head_name: head(fused)
            for head_name, head in self.heads.items()
        }
