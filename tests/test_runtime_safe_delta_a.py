from __future__ import annotations

import json

import torch

from sentinel_graph.runtime_safe_delta_model import (
    EDGE_DELTA_LABEL_MAP,
    FORBIDDEN_GRAPH_FIELDS,
    FORBIDDEN_GRAPH_SUBSTRINGS,
    NODE_DELTA_LABEL_MAP,
    RuntimeSafeEdgeDeltaGAT,
    build_loss,
    collate_runtime_safe_graphs,
    leakage_check_records,
    load_runtime_safe_graph_records,
)


def _sample_record() -> dict:
    node_feature_names = [f"node_f_{i}" for i in range(30)]
    edge_feature_names = [f"edge_f_{i}" for i in range(19)]
    return {
        "graph_id": "traj-1::timestep:1",
        "trajectory_id": "traj-1",
        "episode_id": "ep-1",
        "dataset": "scifact",
        "failure_mode": "clean",
        "timestep": 1,
        "node_ids": ["orchestrator", "retriever", "extractor", "synthesizer", "critic"],
        "node_features": [[0.1 * (i + j) for j in range(30)] for i in range(5)],
        "node_feature_names": node_feature_names,
        "edge_index": [[i, j] for i in range(5) for j in range(5) if i != j],
        "edge_features": [[0.01 * (i + j + k) for k in range(19)] for i in range(5) for j in range(5) if i != j],
        "edge_feature_names": edge_feature_names,
        "graph_level_topology_action_label": "preserve",
        "labels": {
            "graph_level_topology_action_label": "preserve",
            "current_node_weights": [1.0] * 5,
            "next_node_weights": [1.1, 1.0, 0.8, 1.0, 0.05],
            "node_weight_deltas": [0.1, 0.0, -0.2, 0.0, -0.95],
            "node_delta_labels": ["amplify", "preserve", "dampen", "preserve", "quarantine"],
            "current_edge_weights": [1.0] * 20,
            "next_edge_weights": [1.2] * 10 + [0.8] * 10,
            "edge_weight_deltas": [0.2] * 10 + [-0.2] * 10,
            "edge_delta_labels": ["increase"] * 10 + ["decrease"] * 10,
        },
    }


def test_loader_reads_small_runtime_safe_graph_record(tmp_path):
    path = tmp_path / "graphs.jsonl"
    path.write_text(json.dumps(_sample_record()) + "\n", encoding="utf-8")
    records = load_runtime_safe_graph_records(path)
    assert len(records) == 1
    assert records[0]["graph_id"] == "traj-1::timestep:1"


def test_labels_are_separated_from_input_features():
    record = _sample_record()
    assert "labels" in record
    assert "graph_level_topology_action_label" in record
    assert "node_delta_labels" not in record["node_feature_names"]
    assert "edge_delta_labels" not in record["edge_feature_names"]


def test_forbidden_future_or_label_fields_not_used_as_inputs():
    record = _sample_record()
    leakage = leakage_check_records([record])
    assert leakage["passed"]
    for key in record:
        if key in FORBIDDEN_GRAPH_FIELDS:
            continue
        assert not any(substring in key for substring in FORBIDDEN_GRAPH_SUBSTRINGS)


def test_edge_model_forward_pass_returns_edge_logits():
    batch = collate_runtime_safe_graphs([_sample_record()])
    model = RuntimeSafeEdgeDeltaGAT(node_dim=30, edge_dim=19, task="edge")
    outputs = model(batch.node_features, batch.edge_index, batch.edge_features)
    assert outputs["edge_logits"].shape == (20, 3)


def test_node_model_forward_pass_returns_node_logits():
    batch = collate_runtime_safe_graphs([_sample_record()])
    model = RuntimeSafeEdgeDeltaGAT(node_dim=30, edge_dim=19, task="node")
    outputs = model(batch.node_features, batch.edge_index, batch.edge_features)
    assert outputs["node_logits"].shape == (5, 4)


def test_one_training_step_produces_finite_loss():
    batch = collate_runtime_safe_graphs([_sample_record()])
    model = RuntimeSafeEdgeDeltaGAT(node_dim=30, edge_dim=19, task="multitask")
    outputs = model(batch.node_features, batch.edge_index, batch.edge_features)
    edge_loss_fn = build_loss(focal_loss=False, focal_gamma=2.0, class_weights=[1.0] * len(EDGE_DELTA_LABEL_MAP))
    node_loss_fn = build_loss(focal_loss=False, focal_gamma=2.0, class_weights=[1.0] * len(NODE_DELTA_LABEL_MAP))
    loss = edge_loss_fn(outputs["edge_logits"], batch.edge_labels) + node_loss_fn(outputs["node_logits"], batch.node_labels)
    assert torch.isfinite(loss)


def test_no_torch_geometric_dependency_required():
    import sentinel_graph.runtime_safe_delta_model as module

    assert hasattr(module, "RuntimeSafeEdgeDeltaGAT")
