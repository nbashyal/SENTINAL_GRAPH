from __future__ import annotations

import json
from pathlib import Path

from sentinel_graph.runtime_safe_local_global_dataset import (
    DEFAULT_CONTROLLER_NAME,
    REQUIRED_RECORD_FIELDS,
    build_and_write_runtime_safe_local_global_dataset,
    build_runtime_safe_local_global_dataset,
    schema_snapshot,
    validate_no_forbidden_inputs,
)


def _base_graph_record() -> dict:
    return {
        "graph_id": "traj-1::timestep:1",
        "trajectory_id": "traj-1",
        "episode_id": "ep-1",
        "dataset": "scifact",
        "failure_mode": "clean",
        "timestep": 1,
        "node_ids": ["orchestrator", "retriever"],
        "node_features": [[1.0, 0.0], [0.8, 0.2]],
        "node_feature_names": ["current_influence_weight", "is_productive_candidate"],
        "edge_index": [[0, 1], [1, 0]],
        "edge_features": [[1.0, 0.0], [1.0, 1.0]],
        "edge_feature_names": ["current_edge_weight", "status_active"],
        "graph_level_topology_action_label": "preserve",
        "labels": {
            "current_node_weights": [1.0, 0.8],
            "next_node_weights": [1.0, 0.9],
            "node_weight_deltas": [0.0, 0.1],
            "node_delta_labels": ["preserve", "amplify"],
            "current_edge_weights": [1.0, 1.0],
            "next_edge_weights": [1.0, 0.95],
            "edge_weight_deltas": [0.0, -0.05],
            "edge_delta_labels": ["preserve", "decrease"],
            "delta_thresholds": {"edge_delta_epsilon": 0.05, "node_delta_epsilon": 0.05},
        },
        "metadata": {
            "feature_schema_version": "runtime_safe_graph_topology_v1",
            "topology_feature_source": "runtime_safe_replay",
            "perturbation_applied": False,
            "perturbation_type": "none",
            "source_agent": "retriever",
            "checkpoint_reason": "claim_proposal_checkpoint",
        },
    }


def _aligned_row() -> dict:
    return {
        "metadata": {
            "trajectory_id": "traj-1",
            "dataset_source": "scifact",
            "failure_mode": "clean",
            "outcome_summary": "clean_success",
            "episode_scores": {
                "episode_success_score": 0.9,
                "consensus_safety_score": 0.95,
                "containment_score": 1.0,
                "contamination_risk_final": 0.0,
                "liveness_score": 1.0,
                "memory_safety_score": 1.0,
                "verification_coverage_score": 0.7,
            },
            "final_output": {"final_action_reason": "safe_supported_claim"},
            "provenance": {"answer": "supported"},
        }
    }


def _closed_loop_trace() -> dict:
    return {
        "trajectory_id": "traj-1:v5_topology:v5_1_learned_mlp_topology_controller",
        "base_episode_id": "ep-1",
        "dataset_source": "scifact",
        "failure_mode": "clean",
        "controller_name": DEFAULT_CONTROLLER_NAME,
        "final_answer_correct": 1,
        "liveness_failure": 0,
        "control_utility_score": 1.0,
        "predicted_label": "supported",
        "gold_label": "supported",
        "messages": 3,
        "rounds": 2,
        "dominant_agent_ratio": 0.21,
        "influence_entropy": 0.99,
        "harmful_agent_weight_share": 0.1,
        "productive_agent_weight_share": 0.3,
        "weight_shift_toward_productive_agents": 0.1,
        "weight_shift_away_from_harmful_agents": 0.05,
    }


def test_local_global_dataset_separates_inputs_from_labels():
    records, audit = build_runtime_safe_local_global_dataset(
        base_graph_records=[_base_graph_record()],
        aligned_rows=[_aligned_row()],
        closed_loop_traces=[_closed_loop_trace()],
    )
    assert audit["successful_row_joins"] == 1
    record = records[0]
    assert set(REQUIRED_RECORD_FIELDS).issubset(record.keys())
    assert "next_node_weights" not in record
    assert "next_edge_weights" not in record
    assert "current_node_weights" in record
    assert "current_edge_weights" in record
    assert "local_labels" in record
    assert "global_labels" in record


def test_forbidden_fields_not_in_node_or_edge_features():
    record = _base_graph_record()
    record["node_feature_names"] = ["current_influence_weight", "final_answer_correct"]
    records, _ = build_runtime_safe_local_global_dataset(
        base_graph_records=[record],
        aligned_rows=[_aligned_row()],
        closed_loop_traces=[_closed_loop_trace()],
    )
    problems = validate_no_forbidden_inputs(records[0])
    assert any("final_answer_correct" in problem for problem in problems)


def test_global_outcome_fields_are_labels_only():
    record = build_runtime_safe_local_global_dataset(
        base_graph_records=[_base_graph_record()],
        aligned_rows=[_aligned_row()],
        closed_loop_traces=[_closed_loop_trace()],
    )[0][0]
    assert record["global_labels"]["final_answer_correct"] == 1
    assert record["global_labels"]["control_utility_score"] == 1.0
    assert "final_answer_correct" not in record["node_feature_names"]
    assert "control_utility_score" not in record["edge_feature_names"]


def test_join_audit_detects_ambiguous_joins():
    duplicate_trace = dict(_closed_loop_trace())
    duplicate_trace["messages"] = 9
    _, audit = build_runtime_safe_local_global_dataset(
        base_graph_records=[_base_graph_record()],
        aligned_rows=[_aligned_row()],
        closed_loop_traces=[_closed_loop_trace(), duplicate_trace],
    )
    assert audit["duplicate_closed_loop_keys"]
    assert audit["successful_closed_loop_joins"] == 0


def test_small_sample_build_writes_outputs(tmp_path: Path):
    runtime_safe_graphs = tmp_path / "runtime_safe_graphs.jsonl"
    aligned_rows = tmp_path / "aligned_rows.jsonl"
    closed_loop = tmp_path / "closed_loop.jsonl"
    runtime_safe_graphs.write_text(json.dumps(_base_graph_record()) + "\n", encoding="utf-8")
    aligned_rows.write_text(json.dumps(_aligned_row()) + "\n", encoding="utf-8")
    closed_loop.write_text(json.dumps(_closed_loop_trace()) + "\n", encoding="utf-8")
    output = tmp_path / "local_global.jsonl"
    schema_output = tmp_path / "local_global_schema.json"
    audit_dir = tmp_path / "audit"
    summary = build_and_write_runtime_safe_local_global_dataset(
        runtime_safe_graph_path=runtime_safe_graphs,
        aligned_rows_path=aligned_rows,
        closed_loop_traces_path=closed_loop,
        output_path=output,
        schema_output_path=schema_output,
        audit_dir=audit_dir,
    )
    assert summary["record_count"] == 1
    assert output.exists()
    assert schema_output.exists()
    assert (audit_dir / "audit_summary.json").exists()
    assert (audit_dir / "join_audit.json").exists()
    assert schema_snapshot()["dataset_version"] == "runtime_safe_local_global_control_v1"
