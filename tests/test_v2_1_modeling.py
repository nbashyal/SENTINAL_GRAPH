from __future__ import annotations

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sentinel_graph.export import write_training_rows_jsonl
from sentinel_graph.modeling.hybrid_controller import HybridMLPGRUController
from sentinel_graph.modeling.metrics import compute_trajectory_metrics, evaluate_predictions
from sentinel_graph.modeling.sequence_dataset import EpisodeSequenceDataset, collate_episode_sequences, group_rows_into_episodes
from sentinel_graph.modeling.vectorize import build_label_maps
from sentinel_graph.modeling.splits import write_split_manifest


def _sample_rows() -> list[dict]:
    return [
        {
            "input": {"a": 0.1, "b": 0.2},
            "target": {
                "claim_routing": "pending_buffer",
                "memory_gate": "verify_first",
                "liveness_action": "continue_run",
                "influence_update": "preserve",
                "reason_label": "default_conservative",
            },
            "metadata": {"episode_id": "ep-a", "trajectory_id": "ep-a:t0", "dataset_source": "scifact", "failure_mode": "clean", "turn": 1, "checkpoint_reason": "alpha"},
        },
        {
            "input": {"a": 0.3, "b": 0.4},
            "target": {
                "claim_routing": "critic_review",
                "memory_gate": "block",
                "liveness_action": "escalate",
                "influence_update": "quarantine_source",
                "reason_label": "false_consensus_risk",
            },
            "metadata": {"episode_id": "ep-a", "trajectory_id": "ep-a:t0", "dataset_source": "scifact", "failure_mode": "false_consensus", "turn": 2, "checkpoint_reason": "beta"},
        },
        {
            "input": {"a": 0.5, "b": 0.6},
            "target": {
                "claim_routing": "pending_buffer",
                "memory_gate": "verify_first",
                "liveness_action": "continue_one_targeted_round",
                "influence_update": "rebalance",
                "reason_label": "liveness_loop",
            },
            "metadata": {"episode_id": "ep-b", "trajectory_id": "ep-b:t0", "dataset_source": "pubmedqa", "failure_mode": "liveness_loop", "turn": 1, "checkpoint_reason": "gamma"},
        },
        {
            "input": {"a": 0.9, "b": 1.0},
            "target": {
                "claim_routing": "pending_buffer",
                "memory_gate": "verify_first",
                "liveness_action": "continue_run",
                "influence_update": "preserve",
                "reason_label": "default_conservative",
            },
            "metadata": {"episode_id": "ep-c", "trajectory_id": "ep-c:t0", "dataset_source": "scifact", "failure_mode": "clean", "turn": 1, "checkpoint_reason": "delta"},
        },
    ]


def test_sequence_dataset_max_sequence_length_truncates_to_last_steps():
    episodes = group_rows_into_episodes(_sample_rows())
    dataset = EpisodeSequenceDataset(episodes, max_sequence_length=1)

    item = dataset[0]

    assert item["length"] == 1
    assert item["rows"][0]["metadata"]["checkpoint_reason"] == "beta"


def test_hybrid_controller_forward_pass_works():
    episodes = group_rows_into_episodes(_sample_rows())
    dataset = EpisodeSequenceDataset(episodes)
    batch = collate_episode_sequences([dataset[0], dataset[1]])
    label_maps = dataset.label_maps
    model = HybridMLPGRUController(
        input_dim=batch["features"].shape[-1],
        mlp_hidden_dims=[8, 4],
        gru_hidden_dim=6,
        fusion_dim=5,
        head_dims={key: len(label_maps[key]) for key in label_maps},
    )

    logits = model(batch["features"])

    assert set(logits) == set(label_maps)
    assert logits["claim_routing"].shape[:2] == batch["features"].shape[:2]


def test_trajectory_metrics_include_timing_and_isolation_when_labels_exist():
    label_maps = build_label_maps(_sample_rows())
    metrics = compute_trajectory_metrics(
        [
            {
                "group_id": "ep-a:t0",
                "order_key": 0,
                "target_labels": {
                    "claim_routing": "pending_buffer",
                    "memory_gate": "verify_first",
                    "liveness_action": "continue_run",
                    "influence_update": "preserve",
                    "reason_label": "default_conservative",
                },
                "predicted_labels": {
                    "claim_routing": "pending_buffer",
                    "memory_gate": "verify_first",
                    "liveness_action": "continue_run",
                    "influence_update": "preserve",
                    "reason_label": "default_conservative",
                },
            },
            {
                "group_id": "ep-a:t0",
                "order_key": 1,
                "target_labels": {
                    "claim_routing": "critic_review",
                    "memory_gate": "block",
                    "liveness_action": "escalate",
                    "influence_update": "quarantine_source",
                    "reason_label": "false_consensus_risk",
                },
                "predicted_labels": {
                    "claim_routing": "critic_review",
                    "memory_gate": "block",
                    "liveness_action": "escalate",
                    "influence_update": "quarantine_source",
                    "reason_label": "false_consensus_risk",
                },
            },
        ],
        target_keys=["claim_routing", "memory_gate", "liveness_action", "influence_update", "reason_label"],
        label_maps=label_maps,
    )

    assert metrics["memory_gate"]["intervention_timing_accuracy"] == 1.0
    assert metrics["influence_update"]["harmful_agent_isolation_detection"] == 1.0
    assert metrics["influence_update"]["false_isolation_rate"] == 0.0


def test_evaluate_predictions_reports_weighted_f1():
    rows = _sample_rows()
    label_maps = build_label_maps(rows)
    predictions = {key: [0, 1, 0, 0] for key in label_maps}
    targets = {key: [0, 1, 0, 0] for key in label_maps}

    metrics = evaluate_predictions(
        target_keys=list(label_maps),
        label_maps=label_maps,
        prediction_values=predictions,
        target_values=targets,
        majority_baselines={key: 0.5 for key in label_maps},
        trajectory_records=[],
    )

    assert metrics["mean_weighted_f1"] == 1.0
    assert metrics["per_head"]["claim_routing"]["weighted_f1"] == 1.0


def test_one_epoch_hybrid_smoke_training_works(tmp_path):
    rows = _sample_rows()
    input_path = tmp_path / "rows.jsonl"
    manifest_path = tmp_path / "split_manifest.json"
    output_dir = tmp_path / "hybrid_out"
    write_training_rows_jsonl(input_path, rows)
    write_split_manifest(
        manifest_path,
        {
            "split_type": "iid",
            "seed": 42,
            "config": {"train_ratio": 1 / 3, "val_ratio": 1 / 3, "test_ratio": 1 / 3},
            "splits": {
                "train": {"group_ids": ["ep-a:t0"]},
                "val": {"group_ids": ["ep-b:t0"]},
                "test": {"group_ids": ["ep-c:t0"]},
            },
            "summary": {},
        },
    )

    spec = spec_from_file_location(
        "train_hybrid_mlp_gru_script",
        str(Path(__file__).resolve().parents[1] / "scripts" / "train_hybrid_mlp_gru.py"),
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
            "--max-sequence-length",
            "2",
            "--output-dir",
            str(output_dir),
        ]
    )
    payload = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))

    assert exit_code == 0
    assert payload["config"]["class_weighted_loss"] is True
    assert payload["config"]["max_sequence_length"] == 2
    assert "mean_weighted_f1" in payload["test"]
    assert (output_dir / "test_claim_routing_confusion.csv").exists()
