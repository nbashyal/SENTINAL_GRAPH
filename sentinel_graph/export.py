"""Inspectable JSONL export helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable

from .features import training_row_to_feature_dict


def _serialize_row(row: Any) -> dict[str, Any]:
    if isinstance(row, dict):
        return row
    if hasattr(row, "to_dict"):
        return row.to_dict()
    if is_dataclass(row):
        return asdict(row)
    raise TypeError(f"Unsupported JSONL row type: {type(row)!r}")


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_serialize_row(row), sort_keys=True) + "\n")
    return output_path


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_episodes_jsonl(path: str | Path, episodes: Iterable[Any]) -> Path:
    return write_jsonl(path, episodes)


def write_training_rows_jsonl(path: str | Path, training_rows: Iterable[Any]) -> Path:
    return write_jsonl(path, training_rows)


def write_feature_rows_jsonl(path: str | Path, training_rows: Iterable[Any]) -> Path:
    return write_jsonl(
        path,
        [training_row_to_feature_dict(row) for row in training_rows],
    )


def export_simulation_artifacts(
    output_dir: str | Path,
    *,
    episodes: Iterable[Any],
    training_rows: Iterable[Any],
) -> dict[str, Path]:
    output_path = Path(output_dir)
    training_rows_list = list(training_rows)
    return {
        "episodes": write_episodes_jsonl(output_path / "episodes.jsonl", episodes),
        "training_rows": write_training_rows_jsonl(output_path / "training_rows.jsonl", training_rows_list),
        "feature_rows": write_feature_rows_jsonl(output_path / "feature_rows.jsonl", training_rows_list),
    }
