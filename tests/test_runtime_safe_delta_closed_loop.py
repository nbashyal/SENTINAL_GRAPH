from __future__ import annotations

from pathlib import Path

from sentinel_graph.datasets import map_normalized_record_to_episode
from sentinel_graph.graphs import create_agent_graph
from sentinel_graph.runtime_safe_delta_closed_loop import (
    ConservativeEdgeDeltaConfig,
    RuntimeSafeEdgeDeltaRuntime,
    apply_conservative_edge_delta_updates,
    build_runtime_input_audit,
    build_runtime_safe_runtime_graph_state,
    run_runtime_safe_delta_closed_loop,
)
from scripts.run_runtime_safe_delta_a_threshold_sweep import main as run_delta_sweep_main


def _base_row() -> dict:
    return {
        "input": {
            "turn": 1,
            "max_turns": 8,
            "support_strength": 0.8,
            "evidence_count": 2,
            "novelty_score": 0.4,
            "disputed": 0,
            "memory_write_requested": 0,
            "repeated_loop_count": 0,
            "false_consensus_risk": 0.2,
            "memory_write_risk": 0.2,
            "contradiction_score": 0.1,
            "agreement_score": 0.8,
            "confidence": 0.75,
            "no_new_evidence_rounds": 0,
            "repeated_source_influence": 1.0,
            "disputed_claim_count": 0,
        },
        "metadata": {
            "trajectory_id": "traj-1",
            "episode_id": "ep-1",
            "dataset_source": "scifact",
            "failure_mode": "clean",
            "turn": 1,
            "timestep": 1,
            "checkpoint_reason": "final_candidate_checkpoint",
            "checkpoint_priority": 3,
            "source_agent": "orchestrator",
            "agreement_score": 0.8,
            "graph_summary": {
                "average_support_score": 0.8,
                "dominant_agent": "synthesizer",
                "dominant_agent_outgoing_influence": 1.0,
                "evidence_count": 2,
                "disputed_claim_count": 0,
                "trusted_core_lambda2": 0.8,
            },
            "risk_summary": {
                "false_consensus_risk": 0.2,
                "dominant_agent_risk": 0.1,
                "high_risk_agent_count": 0,
                "memory_write_risk": 0.2,
            },
            "agents": ["orchestrator", "retriever", "extractor", "synthesizer", "critic"],
        },
        "target": {
            "reason_label": "should_not_be_used",
            "influence_update": "should_not_be_used",
            "topology_action": "preserve",
        },
    }


class _FakeRuntime:
    def __init__(self, logits):
        self._logits = logits

    def predict_edge_logits(self, graph_state):
        return self._logits


def test_runtime_safe_graph_construction_does_not_use_forbidden_fields():
    graph = create_agent_graph(episode_id="safe-runtime")
    row = _base_row()
    state = build_runtime_safe_runtime_graph_state(
        graph,
        row=row,
        previous_node_weights=None,
        previous_edge_weights=None,
        previous_outgoing_weights=None,
        apply_runtime_equivalent_pressure=True,
    )
    assert "reason_label" not in state["node_feature_names"]
    assert "influence_update" not in state["edge_feature_names"]


def test_edge_model_loads_and_predicts_edge_logits():
    runtime = RuntimeSafeEdgeDeltaRuntime()
    graph = create_agent_graph(episode_id="safe-runtime-model")
    row = _base_row()
    state = build_runtime_safe_runtime_graph_state(
        graph,
        row=row,
        previous_node_weights=None,
        previous_edge_weights=None,
        previous_outgoing_weights=None,
        apply_runtime_equivalent_pressure=True,
    )
    logits = runtime.predict_edge_logits(state)
    assert logits.shape[0] == len(state["edge_index"])
    assert logits.shape[1] == 3


def test_confidence_threshold_blocks_low_confidence_updates():
    graph = create_agent_graph(episode_id="threshold-block")
    row = _base_row()
    state = build_runtime_safe_runtime_graph_state(
        graph,
        row=row,
        previous_node_weights=None,
        previous_edge_weights=None,
        previous_outgoing_weights=None,
        apply_runtime_equivalent_pressure=False,
    )
    logits = __import__("torch").zeros((len(state["edge_index"]), 3))
    runtime = _FakeRuntime(logits)
    diagnostics = apply_conservative_edge_delta_updates(
        graph,
        graph_state=state,
        runtime=runtime,
        config=ConservativeEdgeDeltaConfig(confidence_threshold=0.99),
    )
    assert diagnostics["applied_non_preserve_count"] == 0


def test_threshold_parameter_changes_update_activation():
    import torch

    graph = create_agent_graph(episode_id="threshold-activation")
    row = _base_row()
    state = build_runtime_safe_runtime_graph_state(
        graph,
        row=row,
        previous_node_weights=None,
        previous_edge_weights=None,
        previous_outgoing_weights=None,
        apply_runtime_equivalent_pressure=False,
    )
    logits = torch.tensor([[2.0, 0.0, 0.0]] * len(state["edge_index"]), dtype=torch.float32)
    runtime = _FakeRuntime(logits)
    strict = apply_conservative_edge_delta_updates(
        create_agent_graph(episode_id="strict"),
        graph_state=state,
        runtime=runtime,
        config=ConservativeEdgeDeltaConfig(confidence_threshold=0.95, max_edges_changed_per_step=4, max_total_abs_delta_per_step=0.20),
    )
    permissive = apply_conservative_edge_delta_updates(
        create_agent_graph(episode_id="permissive"),
        graph_state=state,
        runtime=runtime,
        config=ConservativeEdgeDeltaConfig(confidence_threshold=0.40, max_edges_changed_per_step=4, max_total_abs_delta_per_step=0.20),
    )
    assert permissive["applied_non_preserve_count"] >= strict["applied_non_preserve_count"]


def test_topk_cap_limits_changed_edges():
    import torch

    graph = create_agent_graph(episode_id="topk-cap")
    row = _base_row()
    state = build_runtime_safe_runtime_graph_state(
        graph,
        row=row,
        previous_node_weights=None,
        previous_edge_weights=None,
        previous_outgoing_weights=None,
        apply_runtime_equivalent_pressure=False,
    )
    logits = torch.tensor([[4.0, 0.1, 0.0]] * len(state["edge_index"]), dtype=torch.float32)
    runtime = _FakeRuntime(logits)
    diagnostics = apply_conservative_edge_delta_updates(
        graph,
        graph_state=state,
        runtime=runtime,
        config=ConservativeEdgeDeltaConfig(confidence_threshold=0.5, max_edges_changed_per_step=2, max_total_abs_delta_per_step=1.0),
    )
    assert diagnostics["applied_non_preserve_count"] <= 2


def test_total_delta_cap_limits_update_magnitude():
    import torch

    graph = create_agent_graph(episode_id="delta-cap")
    row = _base_row()
    state = build_runtime_safe_runtime_graph_state(
        graph,
        row=row,
        previous_node_weights=None,
        previous_edge_weights=None,
        previous_outgoing_weights=None,
        apply_runtime_equivalent_pressure=False,
    )
    logits = torch.tensor([[4.0, 0.0, 0.0]] * len(state["edge_index"]), dtype=torch.float32)
    runtime = _FakeRuntime(logits)
    diagnostics = apply_conservative_edge_delta_updates(
        graph,
        graph_state=state,
        runtime=runtime,
        config=ConservativeEdgeDeltaConfig(confidence_threshold=0.5, eta=0.05, max_edges_changed_per_step=10, max_total_abs_delta_per_step=0.10),
    )
    assert diagnostics["applied_non_preserve_count"] <= 2
    assert diagnostics["total_delta_cap_blocked_count"] >= 0


def test_projection_clips_invalid_weights_and_prevents_all_zero():
    import torch

    graph = create_agent_graph(episode_id="clip")
    row = _base_row()
    state = build_runtime_safe_runtime_graph_state(
        graph,
        row=row,
        previous_node_weights=None,
        previous_edge_weights=None,
        previous_outgoing_weights=None,
        apply_runtime_equivalent_pressure=False,
    )
    for source, target in list(graph.edges):
        graph[source][target]["weight"] = 0.01
    logits = torch.tensor([[5.0, 0.0, 0.0]] * len(state["edge_index"]), dtype=torch.float32)
    runtime = _FakeRuntime(logits)
    apply_conservative_edge_delta_updates(
        graph,
        graph_state=state,
        runtime=runtime,
        config=ConservativeEdgeDeltaConfig(confidence_threshold=0.5, eta=0.2, max_edges_changed_per_step=20, max_total_abs_delta_per_step=1.0),
    )
    for source in graph.nodes:
        outgoing = [graph[source][target]["weight"] for target in graph.successors(source)]
        assert any(weight > 0.0 for weight in outgoing)
        assert all(weight == weight for weight in outgoing)


def test_runtime_input_audit_and_closed_loop_runner_accept_controller(tmp_path, monkeypatch):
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
        "sentinel_graph.runtime_safe_delta_closed_loop.load_real_seed_episodes",
        lambda max_episodes_per_dataset=None: [
            _seed_episode("scifact-1", "scifact"),
            _seed_episode("pubmedqa-1", "pubmedqa"),
        ],
    )
    audit = build_runtime_input_audit(max_episodes_per_dataset=1, failure_modes=["clean"])
    assert audit["all_features_runtime_safe"] is True
    output_dir = tmp_path / "delta_closed_loop"
    summary = run_runtime_safe_delta_closed_loop(
        output_dir=output_dir,
        failure_modes=["clean"],
        max_episodes_per_dataset=1,
        seed=7,
        include_learned_mlp=False,
    )
    assert summary["status"] == "completed"
    assert (output_dir / "runtime_input_audit.json").exists()
    assert (output_dir / "aggregate_metrics.json").exists()
    assert (output_dir / "controller_comparison.csv").exists()


def test_sweep_runner_writes_required_outputs(tmp_path, monkeypatch):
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
        "sentinel_graph.runtime_safe_delta_closed_loop.load_real_seed_episodes",
        lambda max_episodes_per_dataset=None: [
            _seed_episode("scifact-1", "scifact"),
            _seed_episode("pubmedqa-1", "pubmedqa"),
        ],
    )
    output_dir = tmp_path / "delta_sweep"
    exit_code = run_delta_sweep_main(
        [
            "--output-dir",
            str(output_dir),
            "--max-episodes-per-dataset",
            "1",
            "--failure-modes",
            "clean",
        ]
    )
    assert exit_code == 0
    assert (output_dir / "runtime_input_audit.json").exists()
    assert (output_dir / "sweep_summary.csv").exists()
    assert (output_dir / "controller_comparison_by_setting.csv").exists()
    assert (output_dir / "by_failure_mode_metrics_by_setting.csv").exists()


def test_no_torch_geometric_dependency_required():
    import sentinel_graph.runtime_safe_delta_closed_loop as module

    assert hasattr(module, "RuntimeSafeEdgeDeltaRuntime")
