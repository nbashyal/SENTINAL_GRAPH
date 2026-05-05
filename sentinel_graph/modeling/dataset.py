"""Dataset helpers for feature-based controller training."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from ..datasets import split_records
from ..export import read_jsonl
from .splits import apply_split_manifest, group_id_for_row, read_split_manifest
from .vectorize import TARGET_KEYS, build_label_maps, encode_targets, infer_feature_keys, vectorize_feature_dict


def load_training_row_dicts(path: str | Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"No training rows found at {path}")
    return rows


def count_unique_episodes(rows: list[dict[str, Any]]) -> int:
    return len({group_id_for_row(row) for row in rows})


def load_training_rows_from_manifest(
    rows_path: str | Path,
    manifest_path: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows = load_training_row_dicts(rows_path)
    manifest = read_split_manifest(manifest_path)
    split_rows = apply_split_manifest(rows, manifest)
    return split_rows["train"], split_rows["val"], split_rows["test"], manifest


def split_training_rows(
    rows: list[dict[str, Any]],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1")

    train_rows, remainder = split_records(rows, train_ratio=train_ratio, seed=seed)
    if not remainder:
        return train_rows, [], []
    adjusted_val_ratio = val_ratio / (1.0 - train_ratio)
    val_rows, test_rows = split_records(remainder, train_ratio=adjusted_val_ratio, seed=seed + 1)
    return train_rows, val_rows, test_rows


def compute_majority_baseline_accuracy(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    target_key: str,
) -> float:
    if not train_rows or not eval_rows:
        return 0.0
    majority_label = Counter(str(row["target"][target_key]) for row in train_rows).most_common(1)[0][0]
    correct = sum(1 for row in eval_rows if str(row["target"][target_key]) == majority_label)
    return correct / len(eval_rows)


def compute_feature_scaler(
    rows: list[dict[str, Any]],
    *,
    feature_keys: list[str],
) -> dict[str, dict[str, float]]:
    if not rows:
        raise ValueError("compute_feature_scaler requires at least one training row")

    sums = {key: 0.0 for key in feature_keys}
    sum_squares = {key: 0.0 for key in feature_keys}
    for row in rows:
        feature_vector = vectorize_feature_dict(row["input"], feature_keys)
        for key, value in zip(feature_keys, feature_vector):
            sums[key] += value
            sum_squares[key] += value * value

    row_count = float(len(rows))
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for key in feature_keys:
        mean = sums[key] / row_count
        variance = max((sum_squares[key] / row_count) - (mean * mean), 0.0)
        std = variance ** 0.5
        means[key] = mean
        stds[key] = std if std > 1e-8 else 1.0
    return {"mean": means, "std": stds}


def standardize_feature_vector(
    feature_vector: list[float],
    *,
    feature_keys: list[str],
    scaler_stats: dict[str, dict[str, float]] | None = None,
) -> list[float]:
    if scaler_stats is None:
        return feature_vector

    means = scaler_stats.get("mean", {})
    stds = scaler_stats.get("std", {})
    standardized: list[float] = []
    for key, value in zip(feature_keys, feature_vector):
        mean = float(means.get(key, 0.0))
        std = float(stds.get(key, 1.0)) or 1.0
        standardized.append((value - mean) / std)
    return standardized


def summarize_target_class_distribution(
    rows: list[dict[str, Any]],
    *,
    target_keys: list[str] | None = None,
) -> dict[str, dict[str, int]]:
    distributions: dict[str, dict[str, int]] = {}
    for key in target_keys or TARGET_KEYS:
        counts = Counter(str(row["target"][key]) for row in rows)
        distributions[key] = dict(sorted(counts.items()))
    return distributions


def compute_class_weights(
    rows: list[dict[str, Any]],
    *,
    label_maps: dict[str, dict[str, int]],
    target_keys: list[str] | None = None,
) -> dict[str, list[float]]:
    weights: dict[str, list[float]] = {}
    for key in target_keys or TARGET_KEYS:
        counts = Counter(str(row["target"][key]) for row in rows)
        total = sum(counts.values())
        label_count = len(label_maps[key])
        per_label = [0.0] * label_count
        for label, index in label_maps[key].items():
            count = counts.get(label, 0)
            per_label[index] = 0.0 if count == 0 else total / float(label_count * count)
        weights[key] = per_label
    return weights


class FeatureRowDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        feature_keys: list[str] | None = None,
        label_maps: dict[str, dict[str, int]] | None = None,
        target_keys: list[str] | None = None,
        sequence_dim: bool = True,
        scaler_stats: dict[str, dict[str, float]] | None = None,
    ) -> None:
        if not rows:
            raise ValueError("FeatureRowDataset requires at least one row")
        self.rows = rows
        self.feature_keys = feature_keys or infer_feature_keys(rows)
        self.target_keys = target_keys or TARGET_KEYS
        self.label_maps = label_maps or build_label_maps(rows, self.target_keys)
        self.sequence_dim = sequence_dim
        self.scaler_stats = scaler_stats

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        feature_vector = vectorize_feature_dict(row["input"], self.feature_keys)
        feature_vector = standardize_feature_vector(
            feature_vector,
            feature_keys=self.feature_keys,
            scaler_stats=self.scaler_stats,
        )
        features = torch.tensor([feature_vector], dtype=torch.float32) if self.sequence_dim else torch.tensor(
            feature_vector,
            dtype=torch.float32,
        )
        targets = {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in encode_targets(row["target"], self.label_maps).items()
        }
        metadata = row.get("metadata", {})
        return {
            "features": features,
            "targets": targets,
            "group_id": (
                group_id_for_row(row)
                if metadata.get("trajectory_id") is not None or metadata.get("episode_id") is not None
                else f"row-{index}"
            ),
            "turn": int(metadata.get("turn", 0)),
            "checkpoint_priority": int(metadata.get("checkpoint_priority", 999)),
            "checkpoint_reason": str(metadata.get("checkpoint_reason", "")),
        }
