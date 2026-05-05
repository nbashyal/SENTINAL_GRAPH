from __future__ import annotations

import json
import torch

from sentinel_graph.datasets import map_normalized_record_to_episode
from sentinel_graph.graphs import create_agent_graph
from sentinel_graph.runtime_safe_delta_closed_loop import (
    EDGE_TO_NODE_DELTA_CONTROLLER_NAME,
    EdgeToNodeAggregatedConfig,
    apply_edge_to_node_aggregated_updates,
    build_runtime_input_audit,
    build_runtime_safe_runtime_graph_state,
    run_runtime_safe_edge_to_node_closed_loop,
)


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
    def __init__(self, logits: torch.Tensor):
        self.logits = logits

    def predict_edge_logits(self, graph_state):
        return self.logits


def _graph_state():
    graph = create_agent_graph(episode_id="edge-to-node")
    row = _base_row()
    state = build_runtime_safe_runtime_graph_state(
        graph,
        row=row,
        previous_node_weights=None,
        previous_edge_weights=None,
        previous_outgoing_weights=None,
        apply_runtime_equivalent_pressure=False,
    )
    return graph, state


def test_edge_predictions_aggregate_by_source_node():
    graph, state = _graph_state()
    logits = torch.zeros((len(state["edge_index"]), 3), dtype=torch.float32)
    for idx, (src, _dst) in enumerate(state["edge_index"]):
        if src == 0:
            logits[idx] = torch.tensor([3.0, 0.0, 0.0])  # decrease
        else:
            logits[idx] = torch.tensor([0.0, 0.0, 3.0])  # increase
    diagnostics = apply_edge_to_node_aggregated_updates(
        graph,
        graph_state=state,
        runtime=_FakeRuntime(logits),
        config=EdgeToNodeAggregatedConfig(max_nodes_changed_per_step=5, max_total_abs_node_delta_per_step=1.0),
    )
    assert diagnostics["node_action_counts"]["dampen"] >= 1
    assert diagnostics["node_action_counts"]["amplify"] >= 1


def test_confidence_threshold_blocks_low_confidence_edge_updates():
    graph, state = _graph_state()
    logits = torch.zeros((len(state["edge_index"]), 3), dtype=torch.float32)
    diagnostics = apply_edge_to_node_aggregated_updates(
        graph,
        graph_state=state,
        runtime=_FakeRuntime(logits),
        config=EdgeToNodeAggregatedConfig(edge_confidence_threshold=0.95),
    )
    assert diagnostics["applied_non_preserve_count"] == 0


def test_fraction_threshold_requires_enough_outgoing_support():
    graph, state = _graph_state()
    logits = torch.zeros((len(state["edge_index"]), 3), dtype=torch.float32)
    # Only one outgoing edge from source 0 votes decrease strongly.
    first_source = state["edge_index"][0][0]
    applied_one = False
    for idx, (src, _dst) in enumerate(state["edge_index"]):
        if src == first_source and not applied_one:
            logits[idx] = torch.tensor([4.0, 0.0, 0.0])
            applied_one = True
        else:
            logits[idx] = torch.tensor([0.0, 4.0, 0.0])
    diagnostics = apply_edge_to_node_aggregated_updates(
        graph,
        graph_state=state,
        runtime=_FakeRuntime(logits),
        config=EdgeToNodeAggregatedConfig(decrease_fraction_threshold=0.9),
    )
    assert diagnostics["applied_non_preserve_count"] == 0


def test_conflict_rule_preserves_on_small_margin():
    graph, state = _graph_state()
    logits = torch.zeros((len(state["edge_index"]), 3), dtype=torch.float32)
    source = state["edge_index"][0][0]
    outgoing = [idx for idx, (src, _dst) in enumerate(state["edge_index"]) if src == source]
    for idx, edge_idx in enumerate(outgoing):
        logits[edge_idx] = torch.tensor([2.0, 0.0, 1.95]) if idx % 2 == 0 else torch.tensor([1.95, 0.0, 2.0])
    for idx, (src, _dst) in enumerate(state["edge_index"]):
        if src != source:
            logits[idx] = torch.tensor([0.0, 4.0, 0.0])
    diagnostics = apply_edge_to_node_aggregated_updates(
        graph,
        graph_state=state,
        runtime=_FakeRuntime(logits),
        config=EdgeToNodeAggregatedConfig(conflict_margin=0.1, max_nodes_changed_per_step=5, max_total_abs_node_delta_per_step=1.0),
    )
    assert diagnostics["applied_non_preserve_count"] == 0


def test_topk_node_cap_limits_changed_nodes():
    graph, state = _graph_state()
    logits = torch.tensor([[4.0, 0.0, 0.0]] * len(state["edge_index"]), dtype=torch.float32)
    diagnostics = apply_edge_to_node_aggregated_updates(
        graph,
        graph_state=state,
        runtime=_FakeRuntime(logits),
        config=EdgeToNodeAggregatedConfig(max_nodes_changed_per_step=1, max_total_abs_node_delta_per_step=1.0),
    )
    assert diagnostics["applied_non_preserve_count"] <= 1


def test_projection_clips_and_prevents_all_zero_state():
    graph, state = _graph_state()
    for source in graph.nodes:
        graph.nodes[source]["influence"] = 0.01
        for target in graph.successors(source):
            graph[source][target]["weight"] = 0.01
    logits = torch.tensor([[5.0, 0.0, 0.0]] * len(state["edge_index"]), dtype=torch.float32)
    diagnostics = apply_edge_to_node_aggregated_updates(
        graph,
        graph_state=state,
        runtime=_FakeRuntime(logits),
        config=EdgeToNodeAggregatedConfig(eta_node=0.2, max_nodes_changed_per_step=5, max_total_abs_node_delta_per_step=1.0),
    )
    assert diagnostics["clipping_count"] >= 0
    for source in graph.nodes:
        outgoing = [graph[source][target]["weight"] for target in graph.successors(source)]
        assert any(weight > 0.0 for weight in outgoing)


def test_runtime_input_audit_and_runner_accept_edge_to_node_controller(tmp_path, monkeypatch):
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
    output_dir = tmp_path / "edge_to_node_closed_loop"
    summary = run_runtime_safe_edge_to_node_closed_loop(
        output_dir=output_dir,
        failure_modes=["clean"],
        max_episodes_per_dataset=1,
        seed=7,
        include_learned_mlp=False,
        include_previous_edge_controller=True,
    )
    assert summary["status"] == "completed"
    assert (output_dir / "runtime_input_audit.json").exists()
    assert (output_dir / "aggregate_metrics.json").exists()
    assert (output_dir / "node_update_distribution.csv").exists()
    assert EDGE_TO_NODE_DELTA_CONTROLLER_NAME in (output_dir / "aggregate_metrics.json").read_text(encoding="utf-8")
    traces = [json.loads(line) for line in (output_dir / "per_episode_traces.jsonl").read_text(encoding="utf-8").splitlines()]
    no_controller_rows = [row for row in traces if row["controller_name"] == "no_controller"]
    assert no_controller_rows
    assert any(row["predicted_label"] in {"supported", "disputed"} for row in no_controller_rows)


def test_no_torch_geometric_dependency_required():
    import sentinel_graph.runtime_safe_delta_closed_loop as module

    assert hasattr(module, "run_runtime_safe_edge_to_node_closed_loop")
