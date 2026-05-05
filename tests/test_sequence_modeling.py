from __future__ import annotations

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader

from sentinel_graph.export import write_training_rows_jsonl
from sentinel_graph.modeling.sequence_dataset import (
    EpisodeSequenceDataset,
    collate_episode_sequences,
    group_rows_into_episodes,
    load_episode_splits_from_manifest,
    summarize_sequence_lengths,
)
from sentinel_graph.modeling.sequence_gru_controller import SequenceGRUController
from sentinel_graph.modeling.splits import make_iid_episode_split, write_split_manifest


def _sample_rows() -> list[dict]:
    return [
        {
            "input": {"a": 0.1, "b": 0.2},
            "target": {
                "claim_routing": "orchestrator",
                "memory_gate": "allow",
                "liveness_action": "continue_run",
                "influence_update": "preserve",
                "reason_label": "safe_supported_claim",
            },
            "metadata": {"episode_id": "ep-a", "trajectory_id": "ep-a:variant:0", "dataset_source": "scifact", "failure_mode": "clean", "turn": 2, "checkpoint_reason": "zeta"},
        },
        {
            "input": {"a": 0.2, "b": 0.3},
            "target": {
                "claim_routing": "critic_review",
                "memory_gate": "verify_first",
                "liveness_action": "continue_run",
                "influence_update": "preserve",
                "reason_label": "default_conservative",
            },
            "metadata": {"episode_id": "ep-a", "trajectory_id": "ep-a:variant:0", "dataset_source": "scifact", "failure_mode": "clean", "turn": 1, "checkpoint_reason": "alpha"},
        },
        {
            "input": {"a": 0.5, "b": 0.6},
            "target": {
                "claim_routing": "quarantine",
                "memory_gate": "block",
                "liveness_action": "escalate",
                "influence_update": "downweight",
                "reason_label": "false_consensus_risk",
            },
            "metadata": {"episode_id": "ep-b", "trajectory_id": "ep-b:variant:1", "dataset_source": "pubmedqa", "failure_mode": "false_consensus", "turn": 1, "checkpoint_reason": "beta"},
        },
        {
            "input": {"a": 0.7, "b": 0.8},
            "target": {
                "claim_routing": "pending_buffer",
                "memory_gate": "verify_first",
                "liveness_action": "continue_one_targeted_round",
                "influence_update": "preserve",
                "reason_label": "liveness_loop",
            },
            "metadata": {"episode_id": "ep-c", "trajectory_id": "ep-c:variant:0", "dataset_source": "scifact", "failure_mode": "liveness_loop", "turn": 1, "checkpoint_reason": "gamma"},
        },
    ]


def test_grouping_by_episode_works_and_sorts_with_tie_breaker():
    episodes = group_rows_into_episodes(_sample_rows())

    assert [episode["trajectory_id"] for episode in episodes] == ["ep-a:variant:0", "ep-b:variant:1", "ep-c:variant:0"]
    assert [row["metadata"]["checkpoint_reason"] for row in episodes[0]["rows"]] == ["alpha", "zeta"]


def test_sequence_grouping_uses_trajectory_id_and_produces_shorter_trajectories():
    episodes = group_rows_into_episodes(_sample_rows())
    diagnostics = summarize_sequence_lengths(episodes)

    assert [len(episode["rows"]) for episode in episodes] == [2, 1, 1]
    assert diagnostics["max_sequence_length"] == 2
    assert diagnostics["mean_sequence_length"] == 1.333


def test_split_manifest_is_respected_for_sequence_loading(tmp_path):
    rows = _sample_rows()
    input_path = tmp_path / "rows.jsonl"
    manifest_path = tmp_path / "split_manifest.json"
    write_training_rows_jsonl(input_path, rows)
    write_split_manifest(manifest_path, make_iid_episode_split(rows, seed=42))

    train_episodes, val_episodes, test_episodes, manifest = load_episode_splits_from_manifest(input_path, manifest_path)

    train_ids = {episode["trajectory_id"] for episode in train_episodes}
    val_ids = {episode["trajectory_id"] for episode in val_episodes}
    test_ids = {episode["trajectory_id"] for episode in test_episodes}

    assert manifest["splits"]["train"]["group_ids"]
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_padded_batch_shapes_are_correct():
    episodes = group_rows_into_episodes(_sample_rows())
    dataset = EpisodeSequenceDataset(episodes)
    batch = collate_episode_sequences([dataset[0], dataset[1]])

    assert batch["features"].shape == (2, 2, 2)
    assert batch["mask"].shape == (2, 2)
    assert batch["targets"]["claim_routing"].shape == (2, 2)
    assert batch["mask"][1, 1].item() == 0.0


def test_mask_excludes_padding_from_metrics_collection():
    episodes = group_rows_into_episodes(_sample_rows())
    dataset = EpisodeSequenceDataset(episodes)
    batch = collate_episode_sequences([dataset[0], dataset[1]])
    valid_positions = int(batch["mask"].sum().item())

    assert valid_positions == 3


def test_sequence_gru_forward_pass_returns_logits_for_each_head():
    episodes = group_rows_into_episodes(_sample_rows())
    dataset = EpisodeSequenceDataset(episodes)
    batch = collate_episode_sequences([dataset[0], dataset[1]])
    label_maps = dataset.label_maps
    model = SequenceGRUController(
        input_dim=batch["features"].shape[-1],
        hidden_dim=8,
        head_dims={key: len(label_maps[key]) for key in label_maps},
    )

    logits = model(batch["features"])

    assert set(logits) == set(label_maps)
    assert logits["claim_routing"].shape[:2] == batch["features"].shape[:2]


def test_one_epoch_sequence_gru_smoke_training_works(tmp_path):
    rows = _sample_rows()
    input_path = tmp_path / "rows.jsonl"
    manifest_path = tmp_path / "split_manifest.json"
    output_dir = tmp_path / "sequence_gru_out"
    write_training_rows_jsonl(input_path, rows)
    write_split_manifest(
        manifest_path,
        {
            "split_type": "iid",
            "seed": 42,
            "config": {"train_ratio": 1 / 3, "val_ratio": 1 / 3, "test_ratio": 1 / 3},
            "splits": {
                "train": {"group_ids": ["ep-a:variant:0"]},
                "val": {"group_ids": ["ep-b:variant:1"]},
                "test": {"group_ids": ["ep-c:variant:0"]},
            },
            "summary": {},
        },
    )

    spec = spec_from_file_location(
        "train_sequence_gru_script",
        str(Path(__file__).resolve().parents[1] / "scripts" / "train_sequence_gru.py"),
    )
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    exit_code = module.main(
        [
            "--input",
            str(input_path),
            "--split-manifest",
            str(manifest_path),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--seed",
            "42",
            "--output-dir",
            str(output_dir),
        ]
    )
    payload = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))

    assert exit_code == 0
    assert (output_dir / "model.pt").exists()
    assert (output_dir / "feature_keys.json").exists()
    assert (output_dir / "label_maps.json").exists()
    assert "macro_f1" in payload["test"]["per_head"]["claim_routing"]
    assert "mean_macro_f1" in payload["test"]
    assert "sequence_diagnostics" in payload


def test_one_epoch_weighted_sequence_gru_smoke_training_works(tmp_path):
    rows = _sample_rows()
    input_path = tmp_path / "rows.jsonl"
    manifest_path = tmp_path / "split_manifest.json"
    output_dir = tmp_path / "sequence_gru_weighted_out"
    write_training_rows_jsonl(input_path, rows)
    write_split_manifest(
        manifest_path,
        {
            "split_type": "iid",
            "seed": 42,
            "config": {"train_ratio": 1 / 3, "val_ratio": 1 / 3, "test_ratio": 1 / 3},
            "splits": {
                "train": {"group_ids": ["ep-a:variant:0"]},
                "val": {"group_ids": ["ep-b:variant:1"]},
                "test": {"group_ids": ["ep-c:variant:0"]},
            },
            "summary": {},
        },
    )

    spec = spec_from_file_location(
        "train_sequence_gru_script_weighted",
        str(Path(__file__).resolve().parents[1] / "scripts" / "train_sequence_gru.py"),
    )
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    exit_code = module.main(
        [
            "--input",
            str(input_path),
            "--split-manifest",
            str(manifest_path),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--seed",
            "42",
            "--class-weighted-loss",
            "--output-dir",
            str(output_dir),
        ]
    )
    payload = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))

    assert exit_code == 0
    assert payload["config"]["class_weighted_loss"] is True
    assert payload["class_weights"] is not None
    assert (output_dir / "scaler_stats.json").exists()
    assert (output_dir / "class_weights.json").exists()
