"""Sequence dataset helpers for episode-level GRU training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .dataset import load_training_rows_from_manifest, standardize_feature_vector
from .splits import group_id_for_row
from .vectorize import TARGET_KEYS, build_label_maps, encode_targets, infer_feature_keys, vectorize_feature_dict


CHECKPOINT_REASON_PRIORITY = {
    "claim_proposal_checkpoint": 0,
    "memory_write_checkpoint": 1,
    "verification_checkpoint": 2,
    "final_candidate_checkpoint": 3,
    "liveness_checkpoint": 4,
    "false_consensus_checkpoint": 5,
}


def row_sort_key(row: dict[str, Any], row_index: int) -> tuple[int, int, str, int]:
    metadata = row.get("metadata", {})
    turn = int(metadata.get("turn", 0))
    checkpoint_reason = str(metadata.get("checkpoint_reason", ""))
    checkpoint_priority = int(metadata.get("checkpoint_priority", CHECKPOINT_REASON_PRIORITY.get(checkpoint_reason, 999)))
    return (turn, checkpoint_priority, checkpoint_reason, row_index)


def group_rows_into_episodes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    episodes_by_id: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for row_index, row in enumerate(rows):
        group_id = group_id_for_row(row)
        episodes_by_id.setdefault(group_id, []).append((row_index, row))

    grouped: list[dict[str, Any]] = []
    for episode_id in sorted(episodes_by_id):
        indexed_rows = episodes_by_id[episode_id]
        ordered_rows = [
            row
            for row_index, row in sorted(
                indexed_rows,
                key=lambda item: row_sort_key(item[1], item[0]),
            )
        ]
        grouped.append(
            {
                "trajectory_id": episode_id,
                "rows": ordered_rows,
            }
        )
    return grouped


def summarize_sequence_lengths(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = [len(episode["rows"]) for episode in episodes]
    distribution: dict[str, int] = {}
    for length in sorted(lengths):
        distribution[str(length)] = distribution.get(str(length), 0) + 1
    mean_length = sum(lengths) / len(lengths) if lengths else 0.0
    return {
        "trajectory_count": len(episodes),
        "max_sequence_length": max(lengths, default=0),
        "mean_sequence_length": round(mean_length, 3),
        "length_distribution": distribution,
    }


def load_episode_splits_from_manifest(
    rows_path: str | Path,
    manifest_path: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    train_rows, val_rows, test_rows, manifest = load_training_rows_from_manifest(rows_path, manifest_path)
    return (
        group_rows_into_episodes(train_rows),
        group_rows_into_episodes(val_rows),
        group_rows_into_episodes(test_rows),
        manifest,
    )


class EpisodeSequenceDataset(Dataset):
    def __init__(
        self,
        episodes: list[dict[str, Any]],
        *,
        feature_keys: list[str] | None = None,
        label_maps: dict[str, dict[str, int]] | None = None,
        target_keys: list[str] | None = None,
        scaler_stats: dict[str, dict[str, float]] | None = None,
        max_sequence_length: int | None = None,
    ) -> None:
        if not episodes:
            raise ValueError("EpisodeSequenceDataset requires at least one episode")
        self.episodes = episodes
        flattened_rows = [row for episode in episodes for row in episode["rows"]]
        self.feature_keys = feature_keys or infer_feature_keys(flattened_rows)
        self.target_keys = target_keys or TARGET_KEYS
        self.label_maps = label_maps or build_label_maps(flattened_rows, self.target_keys)
        self.scaler_stats = scaler_stats
        self.max_sequence_length = max_sequence_length

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode = self.episodes[index]
        rows = episode["rows"]
        if self.max_sequence_length is not None:
            rows = rows[-self.max_sequence_length :]
        features = torch.tensor(
            [
                standardize_feature_vector(
                    vectorize_feature_dict(row["input"], self.feature_keys),
                    feature_keys=self.feature_keys,
                    scaler_stats=self.scaler_stats,
                )
                for row in rows
            ],
            dtype=torch.float32,
        )
        targets = {
            key: torch.tensor(
                [encode_targets(row["target"], self.label_maps)[key] for row in rows],
                dtype=torch.long,
            )
            for key in self.target_keys
        }
        return {
            "trajectory_id": episode["trajectory_id"],
            "features": features,
            "targets": targets,
            "length": len(rows),
            "rows": rows,
        }


def collate_episode_sequences(batch: list[dict[str, Any]]) -> dict[str, Any]:
    batch_size = len(batch)
    max_length = max(item["length"] for item in batch)
    feature_dim = batch[0]["features"].shape[1]
    target_keys = list(batch[0]["targets"])

    features = torch.zeros((batch_size, max_length, feature_dim), dtype=torch.float32)
    mask = torch.zeros((batch_size, max_length), dtype=torch.float32)
    targets = {
        key: torch.zeros((batch_size, max_length), dtype=torch.long)
        for key in target_keys
    }
    trajectory_ids: list[str] = []
    lengths: list[int] = []
    rows_by_trajectory: list[list[dict[str, Any]]] = []

    for batch_index, item in enumerate(batch):
        length = item["length"]
        features[batch_index, :length, :] = item["features"]
        mask[batch_index, :length] = 1.0
        for key in target_keys:
            targets[key][batch_index, :length] = item["targets"][key]
        trajectory_ids.append(item["trajectory_id"])
        lengths.append(length)
        rows_by_trajectory.append(item["rows"])

    return {
        "trajectory_ids": trajectory_ids,
        "features": features,
        "targets": targets,
        "mask": mask,
        "lengths": lengths,
        "rows": rows_by_trajectory,
    }
