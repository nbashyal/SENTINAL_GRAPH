from __future__ import annotations

from sentinel_graph.v5_4_graph_native_probe import (
    EDGE_FEATURE_NAMES,
    HAVE_TORCH_GEOMETRIC,
    NODE_FEATURE_NAMES,
    graph_audit_summary,
    reconstruct_raw_graph_records,
)


def _base_row() -> dict:
    return {
        "input": {
            "turn": 1,
            "max_turns": 8,
            "support_strength": 0.82,
            "novelty_score": 0.5,
            "false_consensus_risk": 0.1,
            "memory_write_risk": 0.2,
            "repeated_loop_count": 0,
        },
        "target": {
            "influence_update": "preserve",
            "reason_label": "safe_supported_claim",
            "topology_action": "amplify_productive",
        },
        "metadata": {
            "trajectory_id": "traj-graph-1",
            "episode_id": "traj-graph-1",
            "turn": 1,
            "checkpoint_priority": 0,
            "checkpoint_reason": "claim_proposal_checkpoint",
            "source_agent": "extractor",
            "failure_mode": "clean",
            "dataset_source": "scifact",
            "graph_summary": {
                "average_support_score": 0.82,
                "dominant_agent": None,
                "evidence_count": 2,
                "disputed_claim_count": 0,
            },
            "risk_summary": {
                "false_consensus_risk": 0.1,
                "dominant_agent_risk": 0.0,
                "high_risk_agent_count": 0,
                "memory_write_risk": 0.2,
                "source_agent": "extractor",
            },
            "agents": ["orchestrator", "retriever", "extractor", "synthesizer", "critic"],
        },
    }


def test_graph_audit_summary_reports_expected_feature_names():
    summary = graph_audit_summary([], [], [])
    assert "node_influence" in summary["node_feature_names"]
    assert summary["node_feature_names"] == NODE_FEATURE_NAMES
    assert summary["edge_feature_names"] == EDGE_FEATURE_NAMES


def test_reconstruct_graph_examples_builds_agent_graph_objects():
    raw_records, graphs = reconstruct_raw_graph_records([_base_row()], apply_runtime_equivalent_pressure=True)
    assert len(raw_records) == 1
    assert raw_records[0]["num_nodes"] == 5
    assert raw_records[0]["num_edges"] == 20
    if not HAVE_TORCH_GEOMETRIC:
        assert graphs == []
        return
    graph = graphs[0]
    assert int(graph.num_nodes) == 5
    assert int(graph.edge_index.shape[1]) == 20
    assert graph.x.shape[1] == len(NODE_FEATURE_NAMES)
    assert graph.edge_attr.shape[1] == len(EDGE_FEATURE_NAMES)
    assert graph.topology_action_label == "amplify_productive"
