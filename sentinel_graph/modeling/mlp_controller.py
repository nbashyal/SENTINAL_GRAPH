"""CPU-friendly multi-head MLP controller baseline."""

from __future__ import annotations

import torch
from torch import nn


class FeatureMLPController(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dims: list[int],
        head_dims: dict[str, int],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must not be empty")

        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.heads = nn.ModuleDict(
            {
                head_name: nn.Linear(current_dim, output_dim)
                for head_name, output_dim in head_dims.items()
            }
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim == 3:
            if features.shape[1] != 1:
                raise ValueError("FeatureMLPController expects flat features or singleton sequence length")
            features = features[:, 0, :]
        encoded = self.backbone(features)
        return {
            head_name: head(encoded)
            for head_name, head in self.heads.items()
        }
