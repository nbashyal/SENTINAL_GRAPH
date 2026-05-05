from __future__ import annotations

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sentinel_graph.export import write_training_rows_jsonl
from sentinel_graph.modeling.dataset import (
    FeatureRowDataset,
    compute_class_weights,
    compute_feature_scaler,
    compute_majority_baseline_accuracy,
    count_unique_episodes,
    load_training_row_dicts,
    load_training_rows_from_manifest,
    standardize_feature_vector,
)
from sentinel_graph.modeling.mlp_controller import FeatureMLPController
from sentinel_graph.modeling.splits import (
    group_id_for_row,
    make_iid_episode_split,
    write_split_manifest,
)
from sentinel_graph.modeling.gru_controller import FeatureGRUController
from sentinel_graph.modeling.vectorize import build_label_maps, infer_feature_keys, vectorize_feature_dict
from sentinel_graph.simulator import simulate_episode


def _make_training_rows():
    rows = []
    for dataset_name, seed, failure_mode in [
        ("scifact", 1, "clean"),
        ("scifact", 2, "contamination_overclaim"),
        ("scifact", 3, "memory_poisoning"),
        ("pubmedqa", 1, "clean"),
        ("pubmedqa", 2, "false_consensus"),
        ("pubmedqa", 3, "liveness_loop"),
    ]:
        _, training_rows = simulate_episode(dataset_name=dataset_name, seed=seed, failure_mode=failure_mode)
        rows.extend(training_rows)
    return rows


def test_vectorizer_produces_deterministic_numeric_feature_tensors():
    rows = [row.to_dict() for row in _make_training_rows()]
    feature_keys_a = infer_feature_keys(rows)
    feature_keys_b = infer_feature_keys(rows)

    assert feature_keys_a == feature_keys_b
    vector_a = vectorize_feature_dict(rows[0]["input"], feature_keys_a)
    vector_b = vectorize_feature_dict(rows[0]["input"], feature_keys_b)
    assert vector_a == vector_b
    assert all(isinstance(value, float) for value in vector_a)


def test_dataset_loads_jsonl_rows(tmp_path):
    rows = _make_training_rows()
    path = tmp_path / "training_rows.jsonl"
    write_training_rows_jsonl(path, rows)

    loaded_rows = load_training_row_dicts(path)

    assert len(loaded_rows) == len(rows)
    assert "input" in loaded_rows[0]


def test_label_maps_are_stable():
    rows = [row.to_dict() for row in _make_training_rows()]

    label_maps_a = build_label_maps(rows)
    label_maps_b = build_label_maps(rows)

    assert label_maps_a == label_maps_b


def test_feature_standardization_uses_train_split_only():
    train_rows = [
        {"input": {"a": 1.0, "b": 10.0}, "target": {}, "metadata": {}},
        {"input": {"a": 3.0, "b": 14.0}, "target": {}, "metadata": {}},
    ]
    test_rows = [
        {"input": {"a": 100.0, "b": 1000.0}, "target": {}, "metadata": {}},
    ]
    feature_keys = ["a", "b"]

    scaler_stats = compute_feature_scaler(train_rows, feature_keys=feature_keys)

    assert scaler_stats["mean"]["a"] == pytest.approx(2.0)
    assert scaler_stats["mean"]["b"] == pytest.approx(12.0)
    standardized_test = standardize_feature_vector([100.0, 1000.0], feature_keys=feature_keys, scaler_stats=scaler_stats)
    assert standardized_test[0] > 90.0
    assert standardized_test[1] > 400.0


def test_standardized_train_features_have_zero_mean_and_unit_std():
    rows = [
        {"input": {"a": 1.0, "b": 2.0}, "target": {"claim_routing": "a", "memory_gate": "a", "liveness_action": "a", "influence_update": "a", "reason_label": "a"}, "metadata": {}},
        {"input": {"a": 3.0, "b": 4.0}, "target": {"claim_routing": "a", "memory_gate": "a", "liveness_action": "a", "influence_update": "a", "reason_label": "a"}, "metadata": {}},
        {"input": {"a": 5.0, "b": 6.0}, "target": {"claim_routing": "a", "memory_gate": "a", "liveness_action": "a", "influence_update": "a", "reason_label": "a"}, "metadata": {}},
    ]
    feature_keys = ["a", "b"]
    label_maps = build_label_maps(rows)
    scaler_stats = compute_feature_scaler(rows, feature_keys=feature_keys)
    dataset = FeatureRowDataset(rows, feature_keys=feature_keys, label_maps=label_maps, sequence_dim=False, scaler_stats=scaler_stats)
    features = torch.stack([dataset[index]["features"] for index in range(len(dataset))], dim=0)

    means = features.mean(dim=0)
    stds = features.std(dim=0, unbiased=False)

    assert means.tolist() == pytest.approx([0.0, 0.0], abs=1e-6)
    assert stds.tolist() == pytest.approx([1.0, 1.0], abs=1e-6)


def test_class_weights_are_computed_from_train_labels_only():
    train_rows = [
        {"input": {"a": 1.0}, "target": {"claim_routing": "major", "memory_gate": "allow", "liveness_action": "continue", "influence_update": "keep", "reason_label": "safe"}, "metadata": {}},
        {"input": {"a": 2.0}, "target": {"claim_routing": "major", "memory_gate": "allow", "liveness_action": "continue", "influence_update": "keep", "reason_label": "safe"}, "metadata": {}},
        {"input": {"a": 3.0}, "target": {"claim_routing": "minor", "memory_gate": "allow", "liveness_action": "continue", "influence_update": "keep", "reason_label": "safe"}, "metadata": {}},
    ]
    all_rows = train_rows + [
        {"input": {"a": 4.0}, "target": {"claim_routing": "test_only", "memory_gate": "allow", "liveness_action": "continue", "influence_update": "keep", "reason_label": "safe"}, "metadata": {}},
    ]
    label_maps = build_label_maps(all_rows)

    class_weights = compute_class_weights(train_rows, label_maps=label_maps)

    assert class_weights["claim_routing"][label_maps["claim_routing"]["major"]] == pytest.approx(0.5)
    assert class_weights["claim_routing"][label_maps["claim_routing"]["minor"]] == pytest.approx(1.0)
    assert class_weights["claim_routing"][label_maps["claim_routing"]["test_only"]] == 0.0


def test_model_forward_pass_works():
    rows = [row.to_dict() for row in _make_training_rows()]
    feature_keys = infer_feature_keys(rows)
    label_maps = build_label_maps(rows)
    dataset = FeatureRowDataset(rows, feature_keys=feature_keys, label_maps=label_maps)
    batch = [dataset[0], dataset[1]]
    features = torch.stack([item["features"].squeeze(0) for item in batch], dim=0)
    features = features.unsqueeze(1)
    model = FeatureGRUController(
        input_dim=len(feature_keys),
        hidden_dim=16,
        head_dims={key: len(label_maps[key]) for key in label_maps},
    )

    logits = model(features)

    assert set(logits) == set(label_maps)
    assert logits["claim_routing"].shape[0] == 2


def test_majority_baseline_computation_works():
    rows = [row.to_dict() for row in _make_training_rows()]
    train_rows = rows[:4]
    eval_rows = rows[4:]

    accuracy = compute_majority_baseline_accuracy(train_rows, eval_rows, target_key="claim_routing")

    assert 0.0 <= accuracy <= 1.0


def test_tiny_one_epoch_training_run_works_on_small_generated_dataset(tmp_path):
    rows = _make_training_rows()
    input_path = tmp_path / "training_rows.jsonl"
    output_dir = tmp_path / "model_out"
    write_training_rows_jsonl(input_path, rows)

    spec = spec_from_file_location(
        "train_feature_gru_script",
        str(Path(__file__).resolve().parents[1] / "scripts" / "train_feature_gru.py"),
    )
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    exit_code = module.main(
        [
            "--input",
            str(input_path),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--seed",
            "42",
            "--hidden-dim",
            "16",
            "--output-dir",
            str(output_dir),
        ]
    )
    payload = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))

    assert exit_code == 0
    assert (output_dir / "model.pt").exists()
    assert (output_dir / "feature_keys.json").exists()
    assert (output_dir / "label_maps.json").exists()
    assert (output_dir / "metrics.json").exists()
    assert "test" in payload


def test_tiny_one_epoch_feature_gru_training_run_uses_split_manifest_without_episode_leakage(tmp_path):
    rows = [row.to_dict() for row in _make_training_rows()]
    input_path = tmp_path / "training_rows.jsonl"
    manifest_path = tmp_path / "split_manifest.json"
    output_dir = tmp_path / "gru_manifest_model_out"
    write_training_rows_jsonl(input_path, rows)
    write_split_manifest(manifest_path, make_iid_episode_split(rows, seed=42))

    spec = spec_from_file_location(
        "train_feature_gru_script_manifest",
        str(Path(__file__).resolve().parents[1] / "scripts" / "train_feature_gru.py"),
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
            "--hidden-dim",
            "16",
            "--output-dir",
            str(output_dir),
        ]
    )
    payload = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))

    assert exit_code == 0
    assert payload["config"]["split_manifest"] == str(manifest_path)
    assert payload["manifest_summary"] is not None
    assert payload["dataset_sizes"]["train_episodes"] >= 1
    assert "majority_baseline_accuracy" in payload["test"]["per_head"]["claim_routing"]
    assert "macro_f1" in payload["test"]["per_head"]["claim_routing"]
    assert "mean_macro_f1" in payload["test"]


def test_split_manifest_is_used_correctly_without_episode_leakage(tmp_path):
    rows = [row.to_dict() for row in _make_training_rows()]
    input_path = tmp_path / "training_rows.jsonl"
    manifest_path = tmp_path / "split_manifest.json"
    write_training_rows_jsonl(input_path, rows)
    write_split_manifest(manifest_path, make_iid_episode_split(rows, seed=42))

    train_rows, val_rows, test_rows, manifest = load_training_rows_from_manifest(input_path, manifest_path)

    train_groups = {group_id_for_row(row) for row in train_rows}
    val_groups = {group_id_for_row(row) for row in val_rows}
    test_groups = {group_id_for_row(row) for row in test_rows}

    assert manifest["splits"]["train"]["group_ids"]
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
    assert count_unique_episodes(train_rows) == len(train_groups)


def test_mlp_forward_pass_works():
    rows = [row.to_dict() for row in _make_training_rows()]
    feature_keys = infer_feature_keys(rows)
    label_maps = build_label_maps(rows)
    dataset = FeatureRowDataset(rows, feature_keys=feature_keys, label_maps=label_maps, sequence_dim=False)
    batch = [dataset[0], dataset[1]]
    features = torch.stack([item["features"] for item in batch], dim=0)
    model = FeatureMLPController(
        input_dim=len(feature_keys),
        hidden_dims=[16, 8],
        head_dims={key: len(label_maps[key]) for key in label_maps},
    )

    logits = model(features)

    assert set(logits) == set(label_maps)
    assert logits["claim_routing"].shape == (2, len(label_maps["claim_routing"]))


def test_tiny_one_epoch_feature_mlp_training_run_works_on_small_generated_dataset(tmp_path):
    rows = [row.to_dict() for row in _make_training_rows()]
    input_path = tmp_path / "training_rows.jsonl"
    manifest_path = tmp_path / "split_manifest.json"
    output_dir = tmp_path / "mlp_model_out"
    write_training_rows_jsonl(input_path, rows)
    write_split_manifest(manifest_path, make_iid_episode_split(rows, seed=42))

    spec = spec_from_file_location(
        "train_feature_mlp_script",
        str(Path(__file__).resolve().parents[1] / "scripts" / "train_feature_mlp.py"),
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
            "--hidden-dims",
            "16",
            "8",
            "--output-dir",
            str(output_dir),
        ]
    )
    payload = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))

    assert exit_code == 0
    assert (output_dir / "model.pt").exists()
    assert (output_dir / "feature_keys.json").exists()
    assert (output_dir / "label_maps.json").exists()
    assert (output_dir / "metrics.json").exists()
    assert "majority_baseline_accuracy" in payload["test"]["per_head"]["claim_routing"]
    assert "macro_f1" in payload["test"]["per_head"]["claim_routing"]


def test_weighted_loss_training_runs_for_mlp_and_saves_scaler_and_weights(tmp_path):
    rows = [row.to_dict() for row in _make_training_rows()]
    input_path = tmp_path / "training_rows.jsonl"
    manifest_path = tmp_path / "split_manifest.json"
    output_dir = tmp_path / "mlp_weighted_model_out"
    write_training_rows_jsonl(input_path, rows)
    write_split_manifest(manifest_path, make_iid_episode_split(rows, seed=42))

    spec = spec_from_file_location(
        "train_feature_mlp_script_weighted",
        str(Path(__file__).resolve().parents[1] / "scripts" / "train_feature_mlp.py"),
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
            "--hidden-dims",
            "16",
            "8",
            "--class-weighted-loss",
            "--output-dir",
            str(output_dir),
        ]
    )
    payload = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))

    assert exit_code == 0
    assert payload["config"]["class_weighted_loss"] is True
    assert payload["class_weights"] is not None
    assert payload["scaler_stats"]["mean"]
    assert (output_dir / "scaler_stats.json").exists()
    assert (output_dir / "class_weights.json").exists()


def test_weighted_loss_training_runs_for_feature_gru(tmp_path):
    rows = [row.to_dict() for row in _make_training_rows()]
    input_path = tmp_path / "training_rows.jsonl"
    manifest_path = tmp_path / "split_manifest.json"
    output_dir = tmp_path / "gru_weighted_model_out"
    write_training_rows_jsonl(input_path, rows)
    write_split_manifest(manifest_path, make_iid_episode_split(rows, seed=42))

    spec = spec_from_file_location(
        "train_feature_gru_script_weighted",
        str(Path(__file__).resolve().parents[1] / "scripts" / "train_feature_gru.py"),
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
            "--hidden-dim",
            "16",
            "--class-weighted-loss",
            "--output-dir",
            str(output_dir),
        ]
    )
    payload = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))

    assert exit_code == 0
    assert payload["config"]["class_weighted_loss"] is True
    assert payload["class_weights"] is not None
