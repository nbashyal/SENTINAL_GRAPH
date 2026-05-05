"""Structured multi-head MLP controller for V4."""

from __future__ import annotations

import torch
from torch import nn


class StructuredMultiHeadMLP(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dims: list[int],
        classification_head_dims: dict[str, int],
        regression_heads: list[str] | None = None,
        binary_aux_heads: list[str] | None = None,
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
        self.classification_heads = nn.ModuleDict(
            {
                head_name: nn.Linear(current_dim, output_dim)
                for head_name, output_dim in classification_head_dims.items()
            }
        )
        self.regression_heads = nn.ModuleDict(
            {
                head_name: nn.Linear(current_dim, 1)
                for head_name in (regression_heads or [])
            }
        )
        self.binary_aux_heads = nn.ModuleDict(
            {
                head_name: nn.Linear(current_dim, 1)
                for head_name in (binary_aux_heads or [])
            }
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim == 3:
            if features.shape[1] != 1:
                raise ValueError("StructuredMultiHeadMLP expects flat features or singleton sequence length")
            features = features[:, 0, :]
        encoded = self.backbone(features)
        outputs: dict[str, torch.Tensor] = {
            head_name: head(encoded)
            for head_name, head in self.classification_heads.items()
        }
        outputs.update(
            {
                head_name: head(encoded).squeeze(-1)
                for head_name, head in self.regression_heads.items()
            }
        )
        outputs.update(
            {
                head_name: head(encoded).squeeze(-1)
                for head_name, head in self.binary_aux_heads.items()
            }
        )
        return outputs
