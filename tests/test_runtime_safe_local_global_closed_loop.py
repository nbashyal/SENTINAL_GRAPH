from __future__ import annotations

import json

import torch

from sentinel_graph.datasets import map_normalized_record_to_episode
from sentinel_graph.graphs import create_agent_graph
from sentinel_graph.runtime_safe_delta_closed_loop import build_runtime_safe_runtime_graph_state
from sentinel_graph.runtime_safe_local_global_closed_loop import (
    HIERARCHICAL_LOCAL_GLOBAL_CONTROLLER_NAME,
    HierarchicalLocalGlobalConfig,
    apply_hierarchical_local_global_updates,
    build_runtime_input_audit,
    run_runtime_safe_local_global_closed_loop,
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


class _FakeLocalGlobalRuntime:
    def __init__(self, *, edge_probs: torch.Tensor, node_probs: torch.Tensor, graph_probs: torch.Tensor, success_probs: torch.Tensor, liveness_probs: torch.Tensor, utility_pred: float = 0.0):
        self.edge_probs = edge_probs
        self.node_probs = node_probs
        self.graph_probs = graph_probs
        self.success_probs = success_probs
        self.liveness_probs = liveness_probs
        self.utility_pred = utility_pred

    def predict(self, graph_state: dict[str, object]) -> dict[str, object]:
        return {
            "edge_probs": self.edge_probs,
            "node_probs": self.node_probs,
            "graph_probs": self.graph_probs,
            "success_probs": self.success_probs,
            "liveness_probs": self.liveness_probs,
            "utility_pred": torch.tensor([self.utility_pred], dtype=torch.float32),
        }


def _graph_state():
    graph = create_agent_graph(episode_id="local-global")
    state = build_runtime_safe_runtime_graph_state(
        graph,
        row=_base_row(),
        previous_node_weights=None,
        previous_edge_weights=None,
        previous_outgoing_weights=None,
        apply_runtime_equivalent_pressure=False,
    )
    return graph, state


def test_no_forbidden_fields_used_at_runtime():
    audit = build_runtime_input_audit(max_episodes_per_dataset=1, failure_modes=["clean"])
    assert audit["all_features_runtime_safe"] is True
    assert audit["no_forbidden_fields_used"] is True


def test_global_gate_blocks_low_risk_preserve_state():
    graph, state = _graph_state()
    edge_probs = torch.tensor([[0.1, 0.8, 0.1]] * len(state["edge_index"]), dtype=torch.float32)
    node_probs = torch.tensor([[0.1, 0.8, 0.05, 0.05]] * len(state["node_ids"]), dtype=torch.float32)
    runtime = _FakeLocalGlobalRuntime(
        edge_probs=edge_probs,
        node_probs=node_probs,
        graph_probs=torch.tensor([[0.7, 0.1, 0.1, 0.05, 0.05]], dtype=torch.float32),
        success_probs=torch.tensor([[0.1, 0.9]], dtype=torch.float32),
        liveness_probs=torch.tensor([[0.95, 0.05]], dtype=torch.float32),
    )
    diagnostics = apply_hierarchical_local_global_updates(graph, graph_state=state, runtime=runtime, config=HierarchicalLocalGlobalConfig())
    assert diagnostics["global_gate_allowed"] is False
    assert diagnostics["applied_non_preserve_count"] == 0


def test_graph_action_mode_and_edge_support_constrain_updates():
    graph, state = _graph_state()
    edge_probs = torch.tensor([[0.9, 0.05, 0.05]] * len(state["edge_index"]), dtype=torch.float32)
    node_probs = torch.tensor([[0.9, 0.05, 0.03, 0.02]] * len(state["node_ids"]), dtype=torch.float32)
    runtime = _FakeLocalGlobalRuntime(
        edge_probs=edge_probs,
        node_probs=node_probs,
        graph_probs=torch.tensor([[0.05, 0.05, 0.8, 0.05, 0.05]], dtype=torch.float32),
        success_probs=torch.tensor([[0.7, 0.3]], dtype=torch.float32),
        liveness_probs=torch.tensor([[0.8, 0.2]], dtype=torch.float32),
    )
    diagnostics = apply_hierarchical_local_global_updates(
        graph,
        graph_state=state,
        runtime=runtime,
        config=HierarchicalLocalGlobalConfig(max_nodes_changed_per_step=1),
    )
    assert diagnostics["global_gate_allowed"] is True
    assert diagnostics["applied_non_preserve_count"] <= 1
    assert diagnostics["graph_action"] == "dampen_harmful"


def test_runner_accepts_hierarchical_controller(tmp_path, monkeypatch):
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
        "sentinel_graph.runtime_safe_local_global_closed_loop.load_real_seed_episodes",
        lambda max_episodes_per_dataset=None: [
            _seed_episode("scifact-1", "scifact"),
            _seed_episode("pubmedqa-1", "pubmedqa"),
        ],
    )
    output_dir = tmp_path / "local_global_closed_loop"
    summary = run_runtime_safe_local_global_closed_loop(
        output_dir=output_dir,
        failure_modes=["clean"],
        max_episodes_per_dataset=1,
        seed=7,
    )
    assert summary["status"] == "completed"
    assert (output_dir / "runtime_input_audit.json").exists()
    assert (output_dir / "aggregate_metrics.json").exists()
    assert (output_dir / "global_gate_diagnostics.csv").exists()
    payload = json.loads((output_dir / "aggregate_metrics.json").read_text(encoding="utf-8"))
    assert HIERARCHICAL_LOCAL_GLOBAL_CONTROLLER_NAME in payload["controller_metrics"]
