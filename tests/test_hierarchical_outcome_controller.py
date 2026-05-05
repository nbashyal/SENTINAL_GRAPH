from __future__ import annotations

import json

import torch

from sentinel_graph.datasets import map_normalized_record_to_episode
from sentinel_graph.graphs import create_agent_graph
from sentinel_graph.hierarchical_outcome_controller import (
    GATE_LABEL_MAP,
    HierarchicalClosedLoopConfig,
    HierarchicalOutcomeAwareGAT,
    apply_hierarchical_policy,
    build_runtime_input_audit,
    collate_hierarchical_graphs,
    compute_losses,
    run_hierarchical_outcome_closed_loop,
)
from sentinel_graph.runtime_safe_delta_closed_loop import build_runtime_safe_runtime_graph_state


def _base_record() -> dict:
    node_feature_names = [
        "current_influence_weight",
        "previous_influence_weight",
        "observed_influence_delta",
        "current_outgoing_weight_sum",
    ]
    edge_feature_names = [
        "current_edge_weight",
        "previous_edge_weight",
        "observed_edge_delta",
    ]
    return {
        "graph_id": "g1",
        "trajectory_id": "traj1",
        "graph_level_topology_action_label": "dampen_harmful",
        "node_feature_names": node_feature_names,
        "node_features": [[0.3, 0.3, 0.0, 1.0], [0.2, 0.2, 0.0, 1.0]],
        "edge_feature_names": edge_feature_names,
        "edge_features": [[0.2, 0.2, 0.0], [0.2, 0.2, 0.0]],
        "edge_index": [[0, 1], [1, 0]],
        "local_labels": {
            "edge_delta_labels": ["decrease", "preserve"],
            "node_delta_labels": ["dampen", "preserve"],
        },
        "global_labels": {
            "final_answer_correct": 1,
            "liveness_failure": 0,
            "control_utility_score": 0.5,
        },
    }


def _runtime_row() -> dict:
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
    def __init__(self, *, gate_probs, graph_probs, node_probs, edge_probs, success_probs, liveness_probs, utility_pred=0.0):
        self.payload = {
            "gate_probs": gate_probs,
            "graph_probs": graph_probs,
            "node_probs": node_probs,
            "edge_probs": edge_probs,
            "success_probs": success_probs,
            "liveness_probs": liveness_probs,
            "utility_pred": torch.tensor([utility_pred], dtype=torch.float32),
        }

    def predict(self, graph_state):
        return self.payload


def _graph_state():
    graph = create_agent_graph(episode_id="hier-outcome")
    graph_state = build_runtime_safe_runtime_graph_state(
        graph,
        row=_runtime_row(),
        previous_node_weights=None,
        previous_edge_weights=None,
        previous_outgoing_weights=None,
        apply_runtime_equivalent_pressure=False,
    )
    return graph, graph_state


def _write_checkpoint(model_dir):
    model_dir.mkdir(parents=True, exist_ok=True)
    graph_state = _graph_state()[1]
    model = HierarchicalOutcomeAwareGAT(node_dim=len(graph_state["node_feature_names"]), edge_dim=len(graph_state["edge_feature_names"]), hidden_dim=32, num_heads=4, dropout=0.1)
    config = {
        "node_feature_names": graph_state["node_feature_names"],
        "edge_feature_names": graph_state["edge_feature_names"],
        "hidden_dim": 32,
        "num_heads": 4,
        "dropout": 0.1,
    }
    torch.save({"state_dict": model.state_dict(), "model_config": config}, model_dir / "model.pt")


def test_model_returns_all_heads():
    record = _base_record()
    batch = collate_hierarchical_graphs([record])
    model = HierarchicalOutcomeAwareGAT(node_dim=4, edge_dim=3, hidden_dim=32, num_heads=4, dropout=0.1)
    outputs = model(batch.node_features, batch.edge_index, batch.edge_features, batch.node_batch)
    assert set(outputs) == {"gate_logits", "graph_logits", "node_logits", "edge_logits", "success_logits", "liveness_logits", "utility_pred"}
    assert outputs["gate_logits"].shape[-1] == 2


def test_masks_missing_outcome_labels():
    record = _base_record()
    record["global_labels"] = {
        "final_answer_correct": None,
        "liveness_failure": None,
        "control_utility_score": None,
    }
    batch = collate_hierarchical_graphs([record])
    model = HierarchicalOutcomeAwareGAT(node_dim=4, edge_dim=3, hidden_dim=32, num_heads=4, dropout=0.1)
    outputs = model(batch.node_features, batch.edge_index, batch.edge_features, batch.node_batch)
    total, loss_parts = compute_losses(
        outputs,
        batch,
        task="local_global",
        gate_loss_fn=torch.nn.CrossEntropyLoss(),
        edge_loss_fn=torch.nn.CrossEntropyLoss(),
        node_loss_fn=torch.nn.CrossEntropyLoss(),
        graph_loss_fn=torch.nn.CrossEntropyLoss(),
        success_loss_fn=torch.nn.CrossEntropyLoss(),
        liveness_loss_fn=torch.nn.CrossEntropyLoss(),
        lambda_gate=1.0,
        lambda_graph=1.0,
        lambda_node=1.0,
        lambda_edge=1.0,
        lambda_success=1.0,
        lambda_liveness=1.0,
        lambda_utility=1.0,
    )
    assert torch.isfinite(total)
    assert loss_parts["success"] == 0.0
    assert loss_parts["liveness"] == 0.0
    assert loss_parts["utility"] == 0.0


def test_global_gate_and_edge_support_work():
    graph, state = _graph_state()
    edge_probs = torch.tensor([[0.9, 0.05, 0.05]] * len(state["edge_index"]), dtype=torch.float32)
    node_probs = torch.tensor([[0.9, 0.05, 0.03, 0.02]] * len(state["node_ids"]), dtype=torch.float32)
    runtime = _FakeRuntime(
        gate_probs=torch.tensor([[0.1, 0.9]], dtype=torch.float32),
        graph_probs=torch.tensor([[0.05, 0.05, 0.8, 0.05, 0.05]], dtype=torch.float32),
        node_probs=node_probs,
        edge_probs=edge_probs,
        success_probs=torch.tensor([[0.7, 0.3]], dtype=torch.float32),
        liveness_probs=torch.tensor([[0.8, 0.2]], dtype=torch.float32),
    )
    diagnostics = apply_hierarchical_policy(graph, graph_state=state, runtime=runtime, config=HierarchicalClosedLoopConfig(max_nodes_changed_per_step=1))
    assert diagnostics["global_gate_allowed"] is True
    assert diagnostics["applied_non_preserve_count"] <= 1


def test_runtime_is_leakage_free(tmp_path):
    model_dir = tmp_path / "offline"
    _write_checkpoint(model_dir)
    audit = build_runtime_input_audit(model_dir=model_dir, max_episodes_per_dataset=1, failure_modes=["clean"])
    assert audit["all_features_runtime_safe"] is True
    assert audit["no_forbidden_fields_used"] is True


def test_runner_accepts_controller(tmp_path, monkeypatch):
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
        "sentinel_graph.hierarchical_outcome_controller.load_real_seed_episodes",
        lambda max_episodes_per_dataset=None: [
            _seed_episode("scifact-1", "scifact"),
            _seed_episode("pubmedqa-1", "pubmedqa"),
        ],
    )
    model_dir = tmp_path / "offline"
    _write_checkpoint(model_dir)
    summary = run_hierarchical_outcome_closed_loop(
        output_dir=tmp_path / "closed_loop",
        failure_modes=["clean"],
        max_episodes_per_dataset=1,
        seed=7,
        model_dir=model_dir,
    )
    assert summary["status"] == "completed"
    payload = json.loads((tmp_path / "closed_loop" / "aggregate_metrics.json").read_text(encoding="utf-8"))
    assert "hierarchical_outcome_controller" in payload["controller_metrics"]
