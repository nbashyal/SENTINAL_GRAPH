"""Helpers for V5.3 group-aware topology MLP regularization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .v5_feature_ablation import FEATURE_GROUPS


DEFAULT_GROUP_DROPOUT_CONFIG: dict[str, float] = {
    "edge_relation_features": 0.08,
    "failure_pressure_or_risk_features": 0.15,
    "non_graph_baseline_features": 0.25,
    "influence_weight_features": 0.3,
    "graph_connectivity_features": 0.4,
}


def normalize_group_dropout_config(config_value: str | Path | dict[str, Any] | None) -> dict[str, float]:
    if config_value is None:
        return dict(DEFAULT_GROUP_DROPOUT_CONFIG)
    if isinstance(config_value, dict):
        loaded = config_value
    else:
        text: str
        path = Path(str(config_value))
        if path.exists():
            text = path.read_text(encoding="utf-8")
        else:
            text = str(config_value)
        loaded = json.loads(text)
    normalized: dict[str, float] = {}
    for group_name, probability in DEFAULT_GROUP_DROPOUT_CONFIG.items():
        value = float(loaded.get(group_name, probability))
        if value < 0.0 or value > 1.0:
            raise ValueError(f"Group dropout probability for {group_name} must be between 0 and 1")
        normalized[group_name] = value
    for group_name in loaded:
        if group_name not in FEATURE_GROUPS:
            raise ValueError(f"Unknown feature group in group-dropout config: {group_name}")
    return normalized


def build_group_index_map(feature_keys: list[str]) -> dict[str, list[int]]:
    return {
        group_name: [index for index, key in enumerate(feature_keys) if key in group_features]
        for group_name, group_features in FEATURE_GROUPS.items()
    }


def apply_group_dropout_tensor(
    features: torch.Tensor,
    *,
    group_index_map: dict[str, list[int]],
    group_dropout_config: dict[str, float],
) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError("apply_group_dropout_tensor expects a [batch, feature_dim] tensor")
    dropped = features.clone()
    batch_size = int(dropped.shape[0])
    for group_name, indices in group_index_map.items():
        if not indices:
            continue
        probability = float(group_dropout_config.get(group_name, 0.0))
        if probability <= 0.0:
            continue
        drop_mask = torch.rand(batch_size, device=dropped.device) < probability
        for row_index in drop_mask.nonzero(as_tuple=False).flatten().tolist():
            dropped[row_index, indices] = 0.0
    return dropped
