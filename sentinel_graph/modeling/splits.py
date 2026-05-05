"""Episode-aware split helpers for V2 experiments."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from typing import Any

from ..export import read_jsonl


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"No training rows found at {path}")
    return rows


def _row_metadata_value(row: dict[str, Any], key: str) -> str:
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"Training row missing metadata dict for key '{key}'")
    value = metadata.get(key)
    if value is None:
        raise ValueError(f"Training row missing metadata field '{key}'")
    return str(value)


def group_id_for_row(row: dict[str, Any]) -> str:
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Training row missing metadata dict for grouping")
    if metadata.get("trajectory_id") is not None:
        return str(metadata["trajectory_id"])
    if metadata.get("episode_id") is not None:
        return str(metadata["episode_id"])
    raise ValueError("Training row missing metadata.trajectory_id and metadata.episode_id")


def group_rows_by_episode(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        group_id = group_id_for_row(row)
        grouped[group_id].append(row)
    return dict(sorted(grouped.items()))


def _episode_metadata(rows_by_episode: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, str]]:
    metadata_by_episode: dict[str, dict[str, str]] = {}
    for episode_id, rows in rows_by_episode.items():
        dataset_values = {_row_metadata_value(row, "dataset_source") for row in rows}
        failure_mode_values = {_row_metadata_value(row, "failure_mode") for row in rows}
        if len(dataset_values) != 1:
            raise ValueError(f"Episode '{episode_id}' has inconsistent dataset_source values")
        if len(failure_mode_values) != 1:
            raise ValueError(f"Episode '{episode_id}' has inconsistent failure_mode values")
        metadata_by_episode[episode_id] = {
            "dataset_source": next(iter(dataset_values)),
            "failure_mode": next(iter(failure_mode_values)),
        }
    return metadata_by_episode


def _shuffle_episode_ids(episode_ids: list[str], seed: int) -> list[str]:
    rng = Random(seed)
    shuffled = list(episode_ids)
    rng.shuffle(shuffled)
    return shuffled


def _slice_episode_ids(
    episode_ids: list[str],
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, list[str]]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    if not 0.0 <= test_ratio < 1.0:
        raise ValueError("test_ratio must be between 0 and 1")
    total_ratio = round(train_ratio + val_ratio + test_ratio, 6)
    if total_ratio != 1.0:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
    if not episode_ids:
        raise ValueError("Cannot split empty episode set")

    total = len(episode_ids)
    train_count = max(1, int(round(total * train_ratio)))
    val_count = int(round(total * val_ratio))
    if train_count + val_count >= total:
        val_count = max(0, min(val_count, total - train_count - 1))
    test_count = total - train_count - val_count
    if test_count <= 0:
        test_count = 1
        if val_count > 0:
            val_count -= 1
        else:
            train_count -= 1

    return {
        "train": episode_ids[:train_count],
        "val": episode_ids[train_count : train_count + val_count],
        "test": episode_ids[train_count + val_count :],
    }


def _distribution_for_episode_ids(
    episode_ids: list[str],
    rows_by_episode: dict[str, list[dict[str, Any]]],
    metadata_by_episode: dict[str, dict[str, str]],
) -> dict[str, Any]:
    dataset_counter: Counter[str] = Counter()
    failure_counter: Counter[str] = Counter()
    row_count = 0
    for episode_id in episode_ids:
        row_count += len(rows_by_episode[episode_id])
        dataset_counter[metadata_by_episode[episode_id]["dataset_source"]] += 1
        failure_counter[metadata_by_episode[episode_id]["failure_mode"]] += 1
    return {
        "episode_count": len(episode_ids),
        "row_count": row_count,
        "dataset_source_distribution": dict(sorted(dataset_counter.items())),
        "failure_mode_distribution": dict(sorted(failure_counter.items())),
    }


def _build_manifest(
    *,
    split_type: str,
    seed: int,
    split_episodes: dict[str, list[str]],
    rows_by_episode: dict[str, list[dict[str, Any]]],
    metadata_by_episode: dict[str, dict[str, str]],
    config: dict[str, Any],
) -> dict[str, Any]:
    all_group_ids = [group_id for split_name in ("train", "val", "test") for group_id in split_episodes[split_name]]
    if len(all_group_ids) != len(set(all_group_ids)):
        raise ValueError("Group leakage detected across splits")

    summary = {
        split_name: _distribution_for_episode_ids(split_episodes[split_name], rows_by_episode, metadata_by_episode)
        for split_name in ("train", "val", "test")
    }
    summary["all"] = {
        "episode_count": len(rows_by_episode),
        "row_count": sum(len(rows) for rows in rows_by_episode.values()),
    }
    return {
        "split_type": split_type,
        "seed": seed,
        "config": config,
        "splits": {
            split_name: {"group_ids": split_episodes[split_name]}
            for split_name in ("train", "val", "test")
        },
        "summary": summary,
    }


def summarize_split(rows: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    rows_by_episode = group_rows_by_episode(rows)
    metadata_by_episode = _episode_metadata(rows_by_episode)
    split_episodes = {
        split_name: list(manifest["splits"][split_name].get("group_ids", manifest["splits"][split_name].get("episode_ids", [])))
        for split_name in ("train", "val", "test")
    }
    all_group_ids = [
        group_id
        for split_name in ("train", "val", "test")
        for group_id in split_episodes[split_name]
    ]
    if len(all_group_ids) != len(set(all_group_ids)):
        raise ValueError("Group leakage detected across splits")
    for group_id in all_group_ids:
        if group_id not in rows_by_episode:
            raise ValueError(f"Group '{group_id}' from manifest not found in rows")

    summary = {
        split_name: _distribution_for_episode_ids(split_episodes[split_name], rows_by_episode, metadata_by_episode)
        for split_name in ("train", "val", "test")
    }
    summary["all"] = {
        "episode_count": len(rows_by_episode),
        "row_count": sum(len(grouped_rows) for grouped_rows in rows_by_episode.values()),
    }
    return summary


def make_iid_episode_split(
    rows: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    rows_by_episode = group_rows_by_episode(rows)
    metadata_by_episode = _episode_metadata(rows_by_episode)
    episode_ids = _shuffle_episode_ids(list(rows_by_episode), seed)
    split_episodes = _slice_episode_ids(
        episode_ids,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    return _build_manifest(
        split_type="iid",
        seed=seed,
        split_episodes=split_episodes,
        rows_by_episode=rows_by_episode,
        metadata_by_episode=metadata_by_episode,
        config={
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
        },
    )


def make_heldout_dataset_split(
    rows: list[dict[str, Any]],
    train_dataset: str,
    test_dataset: str,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    rows_by_episode = group_rows_by_episode(rows)
    metadata_by_episode = _episode_metadata(rows_by_episode)
    train_pool = sorted(
        episode_id
        for episode_id, metadata in metadata_by_episode.items()
        if metadata["dataset_source"] == train_dataset
    )
    test_ids = sorted(
        episode_id
        for episode_id, metadata in metadata_by_episode.items()
        if metadata["dataset_source"] == test_dataset
    )
    if not train_pool:
        raise ValueError(f"No episodes found for train_dataset '{train_dataset}'")
    if not test_ids:
        raise ValueError(f"No episodes found for test_dataset '{test_dataset}'")

    shuffled_train_pool = _shuffle_episode_ids(train_pool, seed)
    val_count = int(round(len(shuffled_train_pool) * val_ratio))
    if len(shuffled_train_pool) > 1:
        val_count = min(max(1, val_count), len(shuffled_train_pool) - 1)
    else:
        val_count = 0
    split_episodes = {
        "train": shuffled_train_pool[val_count:],
        "val": shuffled_train_pool[:val_count],
        "test": test_ids,
    }
    return _build_manifest(
        split_type="heldout_dataset",
        seed=seed,
        split_episodes=split_episodes,
        rows_by_episode=rows_by_episode,
        metadata_by_episode=metadata_by_episode,
        config={
            "train_dataset": train_dataset,
            "test_dataset": test_dataset,
            "val_ratio": val_ratio,
        },
    )


def make_heldout_failure_mode_split(
    rows: list[dict[str, Any]],
    train_failure_modes: list[str],
    test_failure_modes: list[str],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    rows_by_episode = group_rows_by_episode(rows)
    metadata_by_episode = _episode_metadata(rows_by_episode)
    train_failure_mode_set = set(train_failure_modes)
    test_failure_mode_set = set(test_failure_modes)
    if train_failure_mode_set & test_failure_mode_set:
        raise ValueError("train_failure_modes and test_failure_modes must be disjoint")

    train_pool = sorted(
        episode_id
        for episode_id, metadata in metadata_by_episode.items()
        if metadata["failure_mode"] in train_failure_mode_set
    )
    test_ids = sorted(
        episode_id
        for episode_id, metadata in metadata_by_episode.items()
        if metadata["failure_mode"] in test_failure_mode_set
    )
    if not train_pool:
        raise ValueError("No episodes found for train_failure_modes")
    if not test_ids:
        raise ValueError("No episodes found for test_failure_modes")

    shuffled_train_pool = _shuffle_episode_ids(train_pool, seed)
    val_count = int(round(len(shuffled_train_pool) * val_ratio))
    if len(shuffled_train_pool) > 1:
        val_count = min(max(1, val_count), len(shuffled_train_pool) - 1)
    else:
        val_count = 0
    split_episodes = {
        "train": shuffled_train_pool[val_count:],
        "val": shuffled_train_pool[:val_count],
        "test": test_ids,
    }
    return _build_manifest(
        split_type="heldout_failure_mode",
        seed=seed,
        split_episodes=split_episodes,
        rows_by_episode=rows_by_episode,
        metadata_by_episode=metadata_by_episode,
        config={
            "train_failure_modes": list(train_failure_modes),
            "test_failure_modes": list(test_failure_modes),
            "val_ratio": val_ratio,
        },
    )


def write_split_manifest(path: str | Path, split: dict[str, Any]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(split, indent=2, sort_keys=True), encoding="utf-8")
    return output_path


def read_split_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def apply_split_manifest(rows: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    rows_by_episode = group_rows_by_episode(rows)
    split_rows: dict[str, list[dict[str, Any]]] = {}
    assigned_group_ids: set[str] = set()
    for split_name in ("train", "val", "test"):
        episode_ids = manifest["splits"][split_name].get("group_ids", manifest["splits"][split_name].get("episode_ids", []))
        split_rows[split_name] = []
        for episode_id in episode_ids:
            if episode_id in assigned_group_ids:
                raise ValueError(f"Group '{episode_id}' appears in more than one split")
            if episode_id not in rows_by_episode:
                raise ValueError(f"Group '{episode_id}' from manifest not found in rows")
            split_rows[split_name].extend(rows_by_episode[episode_id])
            assigned_group_ids.add(episode_id)
    return split_rows
