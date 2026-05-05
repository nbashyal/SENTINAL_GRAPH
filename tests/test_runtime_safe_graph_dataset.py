from __future__ import annotations

import json
from pathlib import Path

from sentinel_graph.runtime_safe_graph_dataset import (
    EDGE_DELTA_EPSILON,
    FORBIDDEN_INPUT_FEATURE_NAMES,
    FORBIDDEN_INPUT_SUBSTRINGS,
    NODE_DELTA_EPSILON,
    REQUIRED_GRAPH_RECORD_FIELDS,
    build_runtime_safe_graph_dataset,
    build_runtime_safe_graph_records,
    dataset_schema,
)


def _base_row(
    *,
    turn: int,
    topology_action: str,
    trajectory_id: str = "traj-safe-1",
    failure_mode: str = "clean",
    source_agent: str = "orchestrator",
) -> dict:
    return {
        "input": {
            "turn": turn,
            "max_turns": 8,
            "support_strength": 0.8,
            "evidence_count": 2,
            "novelty_score": 0.45,
            "disputed": 0,
            "memory_write_requested": 0,
            "repeated_loop_count": 0,
            "false_consensus_risk": 0.2,
            "memory_write_risk": 0.2,
            "contradiction_score": 0.1,
            "agreement_score": 0.7,
            "confidence": 0.75,
            "no_new_evidence_rounds": 0,
            "repeated_source_influence": 1.0,
            "disputed_claim_count": 0,
            "episode_success_score": 1.0,
        },
        "target": {
            "topology_action": topology_action,
            "reason_label": "safe_supported_claim",
            "influence_update": "preserve",
        },
        "metadata": {
            "trajectory_id": trajectory_id,
            "episode_id": "ep-safe-1",
            "turn": turn,
            "timestep": turn,
            "checkpoint_reason": "final_candidate_checkpoint",
            "checkpoint_priority": 3,
            "source_agent": source_agent,
            "failure_mode": failure_mode,
            "dataset_source": "scifact",
            "agreement_score": 0.7,
            "graph_summary": {
                "average_support_score": 0.8,
                "dominant_agent": "synthesizer",
                "evidence_count": 2,
                "disputed_claim_count": 0,
            },
            "risk_summary": {
                "false_consensus_risk": 0.2,
                "dominant_agent_risk": 0.1,
                "high_risk_agent_count": 0,
                "memory_write_risk": 0.2,
            },
            "agents": ["orchestrator", "retriever", "extractor", "synthesizer", "critic"],
        },
    }


def test_runtime_safe_graph_records_exclude_forbidden_input_features():
    records = build_runtime_safe_graph_records(
        [
            _base_row(turn=1, topology_action="preserve"),
            _base_row(turn=2, topology_action="amplify_productive"),
        ]
    )
    assert records
    first = records[0]
    for name in first["node_feature_names"] + first["edge_feature_names"]:
        assert name not in FORBIDDEN_INPUT_FEATURE_NAMES
        assert not any(substring in name for substring in FORBIDDEN_INPUT_SUBSTRINGS)


def test_runtime_safe_graph_records_include_required_fields_and_separate_labels():
    record = build_runtime_safe_graph_records([_base_row(turn=1, topology_action="preserve")])[0]
    assert REQUIRED_GRAPH_RECORD_FIELDS.issubset(record.keys())
    assert "graph_level_topology_action_label" in record
    assert "topology_action" not in record["node_feature_names"]
    assert "topology_action" not in record["edge_feature_names"]
    assert "node_delta_labels" in record["labels"]
    assert "edge_delta_labels" in record["labels"]


def test_delta_labels_match_weight_differences():
    records = build_runtime_safe_graph_records([_base_row(turn=1, topology_action="amplify_productive")])
    record = records[0]
    for delta, label in zip(record["labels"]["node_weight_deltas"], record["labels"]["node_delta_labels"]):
        if label == "amplify":
            assert delta > NODE_DELTA_EPSILON
        elif label == "dampen":
            assert delta < -NODE_DELTA_EPSILON
    for delta, label in zip(record["labels"]["edge_weight_deltas"], record["labels"]["edge_delta_labels"]):
        if label == "increase":
            assert delta > EDGE_DELTA_EPSILON
        elif label == "decrease":
            assert delta < -EDGE_DELTA_EPSILON


def test_build_runtime_safe_graph_dataset_script_like_smoke(tmp_path):
    input_path = tmp_path / "rows.jsonl"
    output_path = tmp_path / "graphs.jsonl"
    schema_path = tmp_path / "schema.json"
    audit_dir = tmp_path / "audit"
    rows = [
        _base_row(turn=1, topology_action="preserve"),
        _base_row(turn=2, topology_action="rebalance"),
    ]
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    summary = build_runtime_safe_graph_dataset(
        input_path=input_path,
        output_path=output_path,
        schema_path=schema_path,
        audit_dir=audit_dir,
        apply_runtime_equivalent_pressure=True,
    )

    payload = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert summary["graph_records"] == 2
    assert len(payload) == 2
    assert schema_path.exists()
    assert (audit_dir / "audit_summary.json").exists()
    assert payload[0]["metadata"]["topology_feature_source"] == "runtime_safe_replay"


def test_dataset_schema_declares_thresholds_and_labels():
    schema = dataset_schema()
    assert schema["delta_thresholds"]["node_delta_epsilon"] == NODE_DELTA_EPSILON
    assert schema["delta_thresholds"]["edge_delta_epsilon"] == EDGE_DELTA_EPSILON
    assert "graph_level" in schema["labels"]
