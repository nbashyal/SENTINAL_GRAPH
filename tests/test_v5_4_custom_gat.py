from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sentinel_graph.v5_4_custom_gat import (
    GRAPH_ACTIONS,
    CustomGATGraphClassifier,
    EdgeAwareGATLayer,
    FocalLoss,
    RawGraphDataset,
    collate_raw_graphs,
    extreme_aware_pool,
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
        "node_features": [[float((idx + j) % 3 == 0) for j in range(node_dim)] for idx in range(5)],
        "edge_index": [[i, j] for i in range(5) for j in range(5) if i != j],
        "edge_features": [[1.0 if k == (edge_idx % edge_dim) else 0.0 for k in range(edge_dim)] for edge_idx in range(20)],
        "num_nodes": 5,
        "num_edges": 20,
    }


def test_edge_aware_gat_layer_forward_returns_finite_attention():
    batch = collate_raw_graphs([_synthetic_graph_record()])
    layer = EdgeAwareGATLayer(input_dim=19, hidden_dim=32, edge_dim=7, num_heads=4, dropout=0.1)

    outputs, attention = layer(
        batch.node_features,
        batch.edge_index,
        batch.edge_features,
        return_attention=True,
    )

    assert outputs.shape == (5, 32)
    assert attention.shape == (20, 4)
    assert torch.isfinite(outputs).all()
    assert torch.isfinite(attention).all()

    target_index = batch.edge_index[1]
    for dst in torch.unique(target_index).tolist():
        edge_positions = (target_index == dst).nonzero(as_tuple=False).flatten()
        dst_attention = attention[edge_positions]
        assert torch.allclose(
            dst_attention.sum(dim=0),
            torch.ones(dst_attention.shape[1]),
            atol=1e-5,
        )


def test_extreme_aware_pool_returns_expected_shape():
    embeddings = torch.randn(10, 16)
    batch_index = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.long)
    harmful = torch.randn(10)
    productive = torch.randn(10)
    outlier = torch.randn(10)

    pooled = extreme_aware_pool(embeddings, batch_index, harmful, productive, outlier)
    assert pooled.shape == (2, 16 * 5 + 3)
    assert torch.isfinite(pooled).all()


def test_custom_gat_classifier_forward_shape_on_synthetic_graph():
    batch = collate_raw_graphs([_synthetic_graph_record()])
    model = CustomGATGraphClassifier(
        node_dim=19,
        edge_dim=7,
        hidden_dim=64,
        num_heads=4,
        num_actions=len(GRAPH_ACTIONS),
        dropout=0.1,
    )
    logits, extras = model(
        batch.node_features,
        batch.edge_index,
        batch.edge_features,
        batch.batch_index,
        return_attention=True,
    )

    assert logits.shape == (1, len(GRAPH_ACTIONS))
    assert extras["pooled_embedding"].shape == (1, 64 * 5 + 3)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(extras["attention_layer1"]).all()
    assert torch.isfinite(extras["attention_layer2"]).all()


def test_custom_gat_training_step_has_finite_loss():
    batch = collate_raw_graphs(
        [
            _synthetic_graph_record(),
            _synthetic_graph_record("dampen_harmful"),
            _synthetic_graph_record("rebalance"),
        ]
    )
    model = CustomGATGraphClassifier(
        node_dim=19,
        edge_dim=7,
        hidden_dim=32,
        num_heads=4,
        num_actions=len(GRAPH_ACTIONS),
        dropout=0.1,
    )
    logits = model(batch.node_features, batch.edge_index, batch.edge_features, batch.batch_index)
    loss = FocalLoss(gamma=2.0)(logits, batch.labels)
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


def test_no_pyg_dependency_required_for_custom_gat_import():
    model = CustomGATGraphClassifier(
        node_dim=19,
        edge_dim=7,
        hidden_dim=32,
        num_heads=4,
        num_actions=len(GRAPH_ACTIONS),
        dropout=0.0,
    )
    assert isinstance(model, CustomGATGraphClassifier)
