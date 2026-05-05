"""Deterministic vectorization helpers for Feature-GRU training."""

from __future__ import annotations

from numbers import Number
from typing import Any


TARGET_KEYS = [
    "claim_routing",
    "memory_gate",
    "liveness_action",
    "influence_update",
    "reason_label",
]


def infer_feature_keys(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        raise ValueError("Cannot infer feature keys from empty rows")
    feature_keys = sorted(rows[0]["input"].keys())
    validate_numeric_features(rows, feature_keys)
    return feature_keys


def validate_numeric_features(rows: list[dict[str, Any]], feature_keys: list[str] | None = None) -> None:
    if not rows:
        raise ValueError("Cannot validate empty rows")
    keys = feature_keys or sorted(rows[0]["input"].keys())
    for row_index, row in enumerate(rows):
        row_keys = sorted(row["input"].keys())
        if row_keys != keys:
            raise ValueError(f"Inconsistent feature keys at row {row_index}")
        for key in keys:
            value = row["input"][key]
            if not isinstance(value, Number):
                raise ValueError(f"Feature '{key}' at row {row_index} is not numeric: {value!r}")


def build_label_maps(
    rows: list[dict[str, Any]],
    target_keys: list[str] | None = None,
) -> dict[str, dict[str, int]]:
    if not rows:
        raise ValueError("Cannot build label maps from empty rows")
    keys = target_keys or TARGET_KEYS
    label_maps: dict[str, dict[str, int]] = {}
    for key in keys:
        labels = sorted({str(row["target"][key]) for row in rows})
        label_maps[key] = {label: index for index, label in enumerate(labels)}
    return label_maps


def vectorize_feature_dict(feature_dict: dict[str, Any], feature_keys: list[str]) -> list[float]:
    vector: list[float] = []
    for key in feature_keys:
        value = feature_dict[key]
        if not isinstance(value, Number):
            raise ValueError(f"Feature '{key}' is not numeric: {value!r}")
        vector.append(float(value))
    return vector


def encode_targets(
    target_dict: dict[str, Any],
    label_maps: dict[str, dict[str, int]],
) -> dict[str, int]:
    encoded: dict[str, int] = {}
    for key, label_map in label_maps.items():
        label = str(target_dict[key])
        if label not in label_map:
            raise ValueError(f"Unknown label '{label}' for target '{key}'")
        encoded[key] = label_map[label]
    return encoded
