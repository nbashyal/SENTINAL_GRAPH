from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sentinel_graph.v5_4_torch_gnn import (
    GRAPH_ACTIONS,
    RawGraphDataset,
    TopologyTorchGNN,
    collate_raw_graphs,
    load_raw_graph_dataset,
)


def _synthetic_graph_record(action: str = "amplify_productive") -> dict:
    node_dim = 19
    edge_dim = 7
    return {
        "trajectory_id": "traj-1",
        "timestep": 1,
        "dataset": "scifact",
        "failure_mode": "clean",
        "topology_action_label": action,
        "node_order": ["orchestrator", "retriever", "extractor", "synthesizer", "critic"],
        "node_feature_names": [f"node_feature_{idx}" for idx in range(node_dim)],
        "edge_feature_names": [f"edge_feature_{idx}" for idx in range(edge_dim)],
        "node_features": [[float(idx == j) for j in range(node_dim)] for idx in range(5)],
        "edge_index": [[i, j] for i in range(5) for j in range(5) if i != j],
        "edge_features": [[1.0] + [0.0] * (edge_dim - 1) for _ in range(20)],
        "num_nodes": 5,
        "num_edges": 20,
    }


def test_torch_gnn_forward_shape_on_synthetic_graph():
    batch = collate_raw_graphs([_synthetic_graph_record()])
    model = TopologyTorchGNN(node_dim=19, edge_dim=7, hidden_dim=32, num_actions=len(GRAPH_ACTIONS), dropout=0.1)
    logits = model(batch.node_features, batch.edge_index, batch.edge_features, batch.batch_index)
    assert logits.shape == (1, len(GRAPH_ACTIONS))


def test_torch_gnn_training_step_has_finite_loss():
    batch = collate_raw_graphs([_synthetic_graph_record(), _synthetic_graph_record("dampen_harmful")])
    model = TopologyTorchGNN(node_dim=19, edge_dim=7, hidden_dim=32, num_actions=len(GRAPH_ACTIONS), dropout=0.1)
    logits = model(batch.node_features, batch.edge_index, batch.edge_features, batch.batch_index)
    loss = torch.nn.CrossEntropyLoss()(logits, batch.labels)
    assert torch.isfinite(loss)
    loss.backward()


def test_raw_graph_dataset_loader_reads_probe_dataset_if_present():
    dataset_path = Path("data/v5_4_graph_native_probe/training_graphs_real_v5_4_topology.pt")
    if not dataset_path.exists():
        pytest.skip("V5.4 graph-native probe dataset is not present")
    payload = load_raw_graph_dataset(dataset_path)
    assert "train" in payload and "val" in payload and "test" in payload
    dataset = RawGraphDataset(payload["train"])
    assert len(dataset) > 0


def test_no_pyg_dependency_required_for_model_import():
    model = TopologyTorchGNN(node_dim=19, edge_dim=7, hidden_dim=16, num_actions=len(GRAPH_ACTIONS), dropout=0.0)
    assert isinstance(model, TopologyTorchGNN)
