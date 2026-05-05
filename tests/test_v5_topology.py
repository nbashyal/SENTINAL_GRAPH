from __future__ import annotations

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from sentinel_graph.export import write_jsonl
from sentinel_graph.v5_classical_topology_controller import choose_classical_topology_action
from sentinel_graph.v5_topology_closed_loop import run_v5_topology_closed_loop
from sentinel_graph.v5_topology import (
    apply_topology_action,
    build_topology_rows,
    compute_graph_topology_features,
    create_agent_graph,
    derive_topology_labels,
    prepare_topology_step,
)


def _base_row(*, influence_update: str = "preserve", reason_label: str = "safe_supported_claim") -> dict:
    return {
        "input": {
            "turn": 2,
            "support_strength": 0.82,
            "evidence_count": 2,
            "novelty_score": 0.4,
            "disputed": 0,
            "memory_write_requested": 0,
            "repeated_loop_count": 0,
            "false_consensus_risk": 0.1,
            "memory_write_risk": 0.2,
            "contradiction_score": 0.0,
        },
        "target": {
            "influence_update": influence_update,
            "reason_label": reason_label,
        },
        "metadata": {
            "trajectory_id": "traj-1",
            "episode_id": "ep-1",
            "turn": 2,
            "checkpoint_reason": "final_candidate_checkpoint",
            "checkpoint_priority": 3,
            "source_agent": "orchestrator",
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
            },
            "agents": ["orchestrator", "retriever", "extractor", "synthesizer", "critic"],
        },
    }


def test_build_topology_rows_adds_features_and_targets():
    rows = build_topology_rows([_base_row()])
    row = rows[0]
    assert "graph_density" in row["input"]
    assert "lambda_2_algebraic_connectivity" in row["input"]
    assert "topology_action" in row["target"]
    assert "fragmentation_risk" in row["target"]
    assert "topology_diagnostics" in row["metadata"]


def test_apply_topology_action_changes_graph_weights():
    graph = create_agent_graph(episode_id="test-graph")
    row = _base_row(influence_update="reduce_source", reason_label="high_impact_weak_claim")
    row["metadata"]["source_agent"] = "synthesizer"
    before = compute_graph_topology_features(graph, row=row)
    apply_topology_action(
        graph,
        action_label="quarantine_outlier",
        productive_agents=["critic"],
        harmful_agents=["synthesizer"],
    )
    after = compute_graph_topology_features(graph, row=row)
    assert after["harmful_agent_weight_share"] < before["harmful_agent_weight_share"]


def test_derive_topology_labels_maps_reduce_source_to_dampen_or_quarantine():
    graph = create_agent_graph(episode_id="test-labels")
    row = _base_row(influence_update="reduce_source", reason_label="high_impact_weak_claim")
    features = compute_graph_topology_features(graph, row=row)
    labels = derive_topology_labels(row, topology_features=features)
    assert labels["topology_action"] in {"dampen_harmful", "quarantine_outlier"}


def test_build_v5_topology_rows_script_smoke(tmp_path):
    input_path = tmp_path / "rows.jsonl"
    output_path = tmp_path / "topology.jsonl"
    write_jsonl(input_path, [_base_row()])

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_v5_topology_rows.py"
    spec = spec_from_file_location("build_v5_topology_rows_script", str(script_path))
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    exit_code = module.main(["--input", str(input_path), "--output", str(output_path)])

    payload = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert exit_code == 0
    assert len(payload) == 1
    assert "topology_action" in payload[0]["target"]


def test_prepare_topology_step_is_shared_and_deterministic():
    graph_a = create_agent_graph(episode_id="shared-a")
    graph_b = create_agent_graph(episode_id="shared-b")
    row = _base_row(influence_update="reduce_source", reason_label="high_impact_weak_claim")
    row["metadata"]["failure_mode"] = "false_consensus"
    row["metadata"]["source_agent"] = "synthesizer"

    prepared_a = prepare_topology_step(
        graph_a,
        row=row,
        previous_outgoing_weights=None,
        apply_runtime_equivalent_pressure=True,
    )
    prepared_b = prepare_topology_step(
        graph_b,
        row=row,
        previous_outgoing_weights=None,
        apply_runtime_equivalent_pressure=True,
    )

    assert prepared_a["topology_features"] == prepared_b["topology_features"]
    assert prepared_a["runtime_metadata"]["topology_feature_source"] == "runtime_aligned"
    assert prepared_a["runtime_metadata"]["perturbation_applied"] is True


def test_aligned_topology_rows_stamp_runtime_metadata():
    rows = build_topology_rows([_base_row()], apply_runtime_equivalent_pressure=True)
    metadata = rows[0]["metadata"]
    assert metadata["topology_feature_source"] == "runtime_aligned"
    assert metadata["feature_schema_version"]
    assert "perturbation_applied" in metadata
    assert "perturbation_type" in metadata


def test_classical_topology_controller_chooses_expected_actions():
    assert choose_classical_topology_action(
        {
            "harmful_agent_weight_share": 0.24,
            "productive_agent_weight_share": 0.18,
            "dominant_agent_ratio": 0.2,
            "influence_entropy": 0.98,
            "connected_component_count": 1.0,
            "lambda_2_algebraic_connectivity": 9.5,
            "support_strength": 0.8,
            "agreement_edge_count": 2.0,
            "disagreement_edge_count": 0.0,
            "contradiction_score": 0.1,
        }
    ) == "dampen_harmful"

    assert choose_classical_topology_action(
        {
            "harmful_agent_weight_share": 0.10,
            "productive_agent_weight_share": 0.15,
            "dominant_agent_ratio": 0.2,
            "influence_entropy": 0.98,
            "connected_component_count": 1.0,
            "lambda_2_algebraic_connectivity": 9.5,
            "support_strength": 0.8,
            "agreement_edge_count": 3.0,
            "disagreement_edge_count": 1.0,
            "contradiction_score": 0.0,
        }
    ) == "amplify_productive"

    assert choose_classical_topology_action(
        {
            "harmful_agent_weight_share": 0.10,
            "productive_agent_weight_share": 0.25,
            "dominant_agent_ratio": 0.31,
            "influence_entropy": 0.90,
            "connected_component_count": 1.0,
            "lambda_2_algebraic_connectivity": 9.5,
            "support_strength": 0.5,
            "agreement_edge_count": 1.0,
            "disagreement_edge_count": 1.0,
            "contradiction_score": 0.0,
        }
    ) == "rebalance"


def test_classical_topology_controller_does_not_depend_on_targets_or_outcomes():
    base_features = {
        "harmful_agent_weight_share": 0.18,
        "productive_agent_weight_share": 0.17,
        "dominant_agent_ratio": 0.2,
        "influence_entropy": 0.99,
        "connected_component_count": 1.0,
        "lambda_2_algebraic_connectivity": 9.0,
        "support_strength": 0.8,
        "agreement_edge_count": 2.0,
        "disagreement_edge_count": 0.0,
        "contradiction_score": 0.0,
    }
    action_a = choose_classical_topology_action(base_features)
    action_b = choose_classical_topology_action(
        {
            **base_features,
            "final_answer_correct": 0.0,
            "control_utility_score": -10.0,
            "oracle_topology_action": 999.0,
        }
    )
    assert action_a == action_b


def test_closed_loop_runner_accepts_classical_topology_controller(tmp_path, monkeypatch):
    from sentinel_graph.datasets import map_normalized_record_to_episode

    def _seed_episode(record_id: str, dataset_source: str):
        return map_normalized_record_to_episode(
            {
                "id": record_id,
                "query": f"Question for {record_id}?",
                "claim": f"Claim for {record_id}",
                "evidence": [f"Evidence for {record_id}"],
                "support_strength": 0.82,
                "novelty_score": 0.6,
                "disputed": False,
                "domain": "biomedicine",
                "dataset_source": dataset_source,
                "provenance": {"raw_id": record_id},
            }
        )

    monkeypatch.setattr(
        "sentinel_graph.v5_topology_closed_loop.load_real_seed_episodes",
        lambda max_episodes_per_dataset=None: [
            _seed_episode("scifact-1", "scifact"),
            _seed_episode("pubmedqa-1", "pubmedqa"),
        ],
    )
    output_dir = tmp_path / "classical_v5"
    summary = run_v5_topology_closed_loop(
        output_dir=output_dir,
        failure_modes=["clean"],
        max_episodes_per_dataset=1,
        seed=13,
        include_classical_controller=True,
    )

    assert "classical_topology_controller" in summary["controllers"]
    assert (output_dir / "aggregate_metrics.json").exists()
    assert (output_dir / "controller_comparison.csv").exists()
    assert (output_dir / "action_distribution.csv").exists()
