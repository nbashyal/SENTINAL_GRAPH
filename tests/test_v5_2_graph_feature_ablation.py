from __future__ import annotations

from sentinel_graph.v5_feature_ablation import categorize_feature_names, describe_feature_mask, resolve_feature_mask


def test_graph_topology_only_mask_excludes_non_graph_features():
    feature_names = [
        "turn",
        "support_strength",
        "graph_density",
        "lambda_2_algebraic_connectivity",
        "influence_entropy",
        "agreement_edge_count",
        "memory_write_risk",
    ]
    selected = resolve_feature_mask(feature_names, "graph_topology_only")
    assert "graph_density" in selected
    assert "lambda_2_algebraic_connectivity" in selected
    assert "influence_entropy" in selected
    assert "agreement_edge_count" in selected
    assert "turn" not in selected
    assert "support_strength" not in selected
    assert "memory_write_risk" not in selected


def test_non_graph_baseline_only_mask_excludes_topology_features():
    feature_names = [
        "turn",
        "support_strength",
        "memory_write_requested",
        "graph_density",
        "dominant_agent_ratio",
    ]
    selected = resolve_feature_mask(feature_names, "non_graph_baseline_only")
    assert selected == ["memory_write_requested", "support_strength", "turn"]


def test_ablation_informed_mask_keeps_edge_risk_and_non_graph_groups():
    feature_names = [
        "agreement_edge_count",
        "memory_write_risk",
        "turn",
        "graph_density",
        "dominant_agent_ratio",
    ]
    selected = resolve_feature_mask(feature_names, "ablation_informed")
    assert "agreement_edge_count" in selected
    assert "memory_write_risk" in selected
    assert "turn" in selected
    assert "graph_density" not in selected
    assert "dominant_agent_ratio" not in selected


def test_describe_feature_mask_reports_group_counts():
    feature_names = [
        "turn",
        "graph_density",
        "dominant_agent_ratio",
        "agreement_edge_count",
        "memory_write_risk",
    ]
    description = describe_feature_mask(feature_names, "full_v5_1_features")
    grouped = categorize_feature_names(feature_names)
    assert description["feature_count"] == len(feature_names)
    assert description["group_counts"]["influence_weight_features"] == len(grouped["influence_weight_features"])
    assert description["group_counts"]["graph_connectivity_features"] == len(grouped["graph_connectivity_features"])
