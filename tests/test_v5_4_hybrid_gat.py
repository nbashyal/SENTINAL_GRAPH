from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sentinel_graph.v5_4_hybrid_gat import (
    HybridGATGraphClassifier,
    HybridGraphDataset,
    build_feature_join_audit,
    build_joined_splits,
    collate_hybrid_graphs,
    filter_engineered_feature_keys,
    hybrid_join_key,
)


def _synthetic_graph_record(action: str = "amplify_productive", *, trajectory_id: str = "traj-1", timestep: int = 2) -> dict:
    node_dim = 19
    edge_dim = 7
    return {
        "trajectory_id": trajectory_id,
        "timestep": timestep,
        "dataset": "scifact",
        "failure_mode": "clean",
        "topology_action_label": action,
        "node_order": ["orchestrator", "retriever", "extractor", "synthesizer", "critic"],
        "node_feature_names": [f"node_feature_{idx}" for idx in range(node_dim)],
        "edge_feature_names": [f"edge_feature_{idx}" for idx in range(edge_dim)],
        "node_features": [[float((idx + j) % 3 == 0) for j in range(node_dim)] for idx in range(5)],
        "edge_index": [[i, j] for i in range(5) for j in range(5) if i != j],
        "edge_features": [[1.0 if k == (edge_idx % edge_dim) else 0.0 for k in range(edge_dim)] for edge_idx in range(20)],
        "num_nodes": 5,
        "num_edges": 20,
    }


def _synthetic_row(*, trajectory_id: str = "traj-1", timestep: int = 2) -> dict:
    return {
        "input": {
            "agreement_edge_count": 4.0,
            "contradiction_edge_count": 1.0,
            "graph_density": 0.9,
            "lambda_2_algebraic_connectivity": 8.5,
            "harmful_agent_weight_share": 0.25,
            "productive_agent_weight_share": 0.35,
            "false_consensus_risk": 0.2,
            "memory_write_risk": 0.1,
            "loop_count": 0.0,
            "turn": float(timestep),
            "support_strength": 0.8,
            "episode_success_score": 1.0,
        },
        "target": {
            "topology_action": "amplify_productive",
        },
        "metadata": {
            "trajectory_id": trajectory_id,
            "timestep": timestep,
            "dataset_source": "scifact",
            "failure_mode": "clean",
        },
    }


def test_hybrid_forward_pass_on_synthetic_graph_and_features():
    joined = [
        {
            "join_key": hybrid_join_key(trajectory_id="traj-1", timestep=2, dataset="scifact", failure_mode="clean"),
            "graph_record": _synthetic_graph_record(),
            "row": _synthetic_row(),
        }
    ]
    dataset = HybridGraphDataset(joined, engineered_feature_keys=filter_engineered_feature_keys([_synthetic_row()]))
    batch = collate_hybrid_graphs([dataset[0]])
    model = HybridGATGraphClassifier(
        node_dim=19,
        edge_dim=7,
        engineered_dim=len(dataset.engineered_feature_keys),
        hidden_dim=32,
        engineered_hidden_dim=32,
        num_heads=4,
        num_actions=5,
        dropout=0.1,
        fusion="gated",
    )
    logits, diagnostics = model(
        batch.node_features,
        batch.edge_index,
        batch.edge_features,
        batch.batch_index,
        batch.engineered_features,
        return_diagnostics=True,
    )
    assert logits.shape == (1, 5)
    assert diagnostics["graph_embedding"].shape[0] == 1
    assert diagnostics["engineered_embedding"].shape == (1, 32)


def test_hybrid_training_step_has_finite_loss():
    joined = [
        {
            "join_key": hybrid_join_key(trajectory_id=f"traj-{i}", timestep=2, dataset="scifact", failure_mode="clean"),
            "graph_record": _synthetic_graph_record(action=action, trajectory_id=f"traj-{i}"),
            "row": _synthetic_row(trajectory_id=f"traj-{i}"),
        }
        for i, action in enumerate(["amplify_productive", "dampen_harmful", "rebalance"], start=1)
    ]
    dataset = HybridGraphDataset(joined, engineered_feature_keys=filter_engineered_feature_keys([joined[0]["row"]]))
    batch = collate_hybrid_graphs([dataset[index] for index in range(len(dataset))])
    model = HybridGATGraphClassifier(
        node_dim=19,
        edge_dim=7,
        engineered_dim=len(dataset.engineered_feature_keys),
        hidden_dim=32,
        engineered_hidden_dim=32,
        num_heads=4,
        num_actions=5,
        dropout=0.1,
    )
    logits = model(
        batch.node_features,
        batch.edge_index,
        batch.edge_features,
        batch.batch_index,
        batch.engineered_features,
    )
    loss = torch.nn.CrossEntropyLoss()(logits, batch.labels)
    assert logits.shape == (3, 5)
    assert torch.isfinite(loss)
    loss.backward()


def test_feature_join_matches_graphs_to_rows():
    payload = {
        "train": [_synthetic_graph_record()],
        "val": [],
        "test": [],
        "node_feature_names": [f"node_feature_{idx}" for idx in range(19)],
        "edge_feature_names": [f"edge_feature_{idx}" for idx in range(7)],
        "action_labels": [],
    }
    rows = [_synthetic_row()]
    audit, joined_splits = build_joined_splits(payload, rows)
    assert audit["successful_joins"] == 1
    assert len(joined_splits["train"]) == 1


def test_feature_join_audit_reports_duplicates():
    payload = {
        "train": [_synthetic_graph_record(), _synthetic_graph_record()],
        "val": [],
        "test": [],
        "node_feature_names": [f"node_feature_{idx}" for idx in range(19)],
        "edge_feature_names": [f"edge_feature_{idx}" for idx in range(7)],
        "action_labels": [],
    }
    rows = [_synthetic_row()]
    audit, _, _ = build_feature_join_audit(payload, rows)
    assert audit["duplicate_graph_join_keys"]


def test_leakage_filter_excludes_target_and_outcome_like_fields():
    row = _synthetic_row()
    feature_keys = filter_engineered_feature_keys([row])
    assert "episode_success_score" not in feature_keys
    assert "graph_density" in feature_keys
    assert "support_strength" in feature_keys


def test_no_pyg_dependency_required_for_hybrid_import():
    model = HybridGATGraphClassifier(
        node_dim=19,
        edge_dim=7,
        engineered_dim=8,
        hidden_dim=32,
        engineered_hidden_dim=32,
        num_heads=4,
        num_actions=5,
        dropout=0.0,
    )
    assert isinstance(model, HybridGATGraphClassifier)


def test_hybrid_dataset_can_be_built_if_probe_dataset_exists():
    graph_path = Path("data/v5_4_graph_native_probe/training_graphs_real_v5_4_topology.pt")
    rows_path = Path("data/training_rows_real_v5_1_topology_aligned.jsonl")
    if not graph_path.exists() or not rows_path.exists():
        pytest.skip("Hybrid probe datasets are not present")
