from __future__ import annotations

import torch

from sentinel_graph.v5_group_regularization import (
    build_group_index_map,
    normalize_group_dropout_config,
    apply_group_dropout_tensor,
)


def test_normalize_group_dropout_config_merges_defaults():
    config = normalize_group_dropout_config({"edge_relation_features": 0.05})
    assert config["edge_relation_features"] == 0.05
    assert "graph_connectivity_features" in config
    assert 0.0 <= config["graph_connectivity_features"] <= 1.0


def test_build_group_index_map_assigns_expected_features():
    feature_keys = [
        "agreement_edge_count",
        "memory_write_risk",
        "turn",
        "dominant_agent_ratio",
        "graph_density",
    ]
    index_map = build_group_index_map(feature_keys)
    assert index_map["edge_relation_features"] == [0]
    assert index_map["failure_pressure_or_risk_features"] == [1]
    assert index_map["non_graph_baseline_features"] == [2]
    assert index_map["influence_weight_features"] == [3]
    assert index_map["graph_connectivity_features"] == [4]


def test_apply_group_dropout_tensor_zeroes_selected_groups():
    torch.manual_seed(0)
    features = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
        ],
        dtype=torch.float32,
    )
    dropped = apply_group_dropout_tensor(
        features,
        group_index_map={
            "edge_relation_features": [0, 1],
            "non_graph_baseline_features": [2, 3],
        },
        group_dropout_config={
            "edge_relation_features": 1.0,
            "non_graph_baseline_features": 0.0,
        },
    )
    assert torch.allclose(dropped[:, :2], torch.zeros_like(dropped[:, :2]))
    assert torch.equal(dropped[:, 2:], features[:, 2:])
