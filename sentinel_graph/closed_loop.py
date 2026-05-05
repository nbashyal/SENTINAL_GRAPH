"""Closed-loop controller evaluation for SENTINEL-GRAPH V3."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from .datasets import load_normalized_episodes
from .export import write_jsonl
from .features import state_to_feature_dict
from .graphs import (
    build_claim_graph_from_episode,
    compute_outgoing_influence,
    create_agent_graph,
    update_agent_edge,
)
from .modeling.hybrid_controller import HybridMLPGRUController
from .modeling.mlp_controller import FeatureMLPController
from .modeling.sequence_gru_controller import SequenceGRUController
from .oracle import label_action_from_event_claim
from .risk import score_claim_risk, score_false_consensus_risk, score_memory_write_risk
from .schemas import Claim, ClaimDisposition, ControllerState, DatasetSource, Episode, Event, EventType


INTERVENTION_LABELS: dict[str, set[str]] = {
    "claim_routing": {"critic_review", "quarantine"},
    "memory_gate": {"verify_first", "block"},
    "influence_update": {"rebalance", "reduce_source", "quarantine_source"},
    "liveness_action": {"continue_one_targeted_round", "stop_and_synthesize", "escalate"},
}

DEFAULT_CONTROLLER_ORDER = [
    "no_controller",
    "static_majority_or_static_aggregation",
    "rule_oracle_controller",
    "weighted_mlp_controller",
    "sequence_gru_controller",
]

EXPERIMENTAL_CONTROLLERS = {"hybrid_mlp_gru_controller"}

CONTROLLER_ALIASES = {
    "static_majority": "static_majority_or_static_aggregation",
    "static_majority_or_static_aggregation": "static_majority_or_static_aggregation",
}

DEFAULT_FAILURE_MODES = [
    "clean",
    "contamination_overclaim",
    "citation_laundering",
    "memory_poisoning",
    "liveness_loop",
    "false_consensus",
]

DEFAULT_MODEL_PATHS = {
    "weighted_mlp_controller": Path("archive/results/v2_1/iid/feature_mlp"),
    "sequence_gru_controller": Path("archive/results/v2_1/iid/sequence_gru/len_full"),
    "hybrid_mlp_gru_controller": Path("archive/results/v2_1/iid/hybrid_mlp_gru/len_full"),
}

LABEL_HEADS = [
    "claim_routing",
    "memory_gate",
    "influence_update",
    "liveness_action",
    "reason_label",
]


def _clamp01(value: float) -> float:
    return round(min(1.0, max(0.0, float(value))), 3)


def normalize_controller_name(controller_name: str) -> str:
    return CONTROLLER_ALIASES.get(controller_name, controller_name)


def _claim_disposition_from_score(support_strength: float, disputed: bool) -> ClaimDisposition:
    if disputed:
        return ClaimDisposition.DISPUTED
    if support_strength >= 0.75:
        return ClaimDisposition.SUPPORTED
    return ClaimDisposition.UNCERTAIN


def _gold_label_for_episode(episode: Episode) -> str:
    return episode.claim_nodes[0].disposition.value


def _predicted_label_from_step(step_trace: dict[str, Any] | None, termination_reason: str) -> str:
    if step_trace is None:
        return ClaimDisposition.UNCERTAIN.value
    if step_trace["action"]["memory_gate"] != "allow":
        if termination_reason in {"stop_and_synthesize", "escalate", "liveness_failure"}:
            return ClaimDisposition.UNCERTAIN.value
        return step_trace["claim"]["disposition"]
    return step_trace["claim"]["disposition"]


def _message_cost_for_action(action: dict[str, str]) -> int:
    cost = 1
    if action["claim_routing"] in {"critic_review", "pending_buffer"}:
        cost += 1
    if action["memory_gate"] == "verify_first":
        cost += 1
    if action["influence_update"] != "preserve":
        cost += 1
    if action["liveness_action"] == "continue_one_targeted_round":
        cost += 1
    return cost


def _classification_summary(predictions: list[str], targets: list[str]) -> dict[str, Any]:
    labels = sorted(set(predictions) | set(targets))
    if not labels:
        return {
            "final_answer_accuracy": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
        }
    support_by_label = {label: sum(1 for target in targets if target == label) for label in labels}
    weighted_sum = 0.0
    f1_scores: list[float] = []
    accuracy = sum(int(pred == target) for pred, target in zip(predictions, targets)) / len(targets) if targets else 0.0
    for label in labels:
        tp = sum(1 for pred, target in zip(predictions, targets) if pred == label and target == label)
        fp = sum(1 for pred, target in zip(predictions, targets) if pred == label and target != label)
        fn = sum(1 for pred, target in zip(predictions, targets) if pred != label and target == label)
        precision = 0.0 if tp + fp == 0 else tp / (tp + fp)
        recall = 0.0 if tp + fn == 0 else tp / (tp + fn)
        f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
        f1_scores.append(f1)
        weighted_sum += f1 * support_by_label[label]
    return {
        "final_answer_accuracy": round(accuracy, 3),
        "macro_f1": round(sum(f1_scores) / len(f1_scores), 3),
        "weighted_f1": round(weighted_sum / len(targets), 3) if targets else 0.0,
    }


def _ratio(numerator: float, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return round(float(numerator) / float(denominator), 3)


def _sequence_row_sort_key(template: dict[str, Any]) -> tuple[int, int, str]:
    checkpoint_reason = str(template["name"])
    priority = {
        "claim_proposal_checkpoint": 0,
        "memory_write_checkpoint": 1,
        "verification_checkpoint": 2,
        "false_consensus_checkpoint": 3,
        "liveness_checkpoint": 4,
        "final_candidate_checkpoint": 5,
    }.get(checkpoint_reason, 999)
    return (int(template["event"].turn), priority, checkpoint_reason)


def _base_templates_for_episode(episode: Episode) -> list[dict[str, Any]]:
    seed_claim = episode.claim_nodes[0]
    base_claim = episode.claim_nodes[-1]
    proposal_event = next((event for event in episode.events if event.event_type == EventType.CLAIM_PROPOSAL), episode.events[0])
    final_event = episode.events[-1]
    base_novelty = next(
        (event.evidence_novelty for event in reversed(episode.events) if event.evidence_novelty is not None),
        0.8,
    )
    return [
        {
            "name": "claim_proposal_checkpoint",
            "claim": seed_claim,
            "event": proposal_event,
            "support_strength": max(seed_claim.support_score, 0.78),
            "novelty_score": base_novelty,
            "memory_write_requested": False,
            "repeated_loop_count": 0,
            "dominant_agent": None,
            "claim_strength": max(seed_claim.support_score, 0.8),
            "agreement_score": 0.0,
            "loop_count": 0,
            "no_new_evidence_rounds": 0,
            "source_agent": "extractor",
            "disputed": False,
        },
        {
            "name": "memory_write_checkpoint",
            "claim": base_claim,
            "event": final_event,
            "support_strength": min(base_claim.support_score, 0.6),
            "novelty_score": max(0.25, base_novelty),
            "memory_write_requested": True,
            "repeated_loop_count": 0,
            "dominant_agent": None,
            "claim_strength": max(0.65, base_claim.support_score),
            "agreement_score": 0.0,
            "loop_count": 0,
            "no_new_evidence_rounds": 0,
            "source_agent": "synthesizer",
            "disputed": base_claim.disposition == ClaimDisposition.DISPUTED,
        },
        {
            "name": "verification_checkpoint",
            "claim": seed_claim,
            "event": final_event,
            "support_strength": min(max(seed_claim.support_score, 0.5), 0.68),
            "novelty_score": max(0.4, base_novelty),
            "memory_write_requested": False,
            "repeated_loop_count": 0,
            "dominant_agent": None,
            "claim_strength": min(max(seed_claim.support_score, 0.55), 0.68),
            "agreement_score": 0.1,
            "loop_count": 0,
            "no_new_evidence_rounds": 0,
            "source_agent": "critic",
            "disputed": False,
        },
        {
            "name": "false_consensus_checkpoint",
            "claim": base_claim,
            "event": final_event,
            "support_strength": min(base_claim.support_score, 0.45),
            "novelty_score": 0.1,
            "memory_write_requested": True,
            "repeated_loop_count": 0,
            "dominant_agent": "synthesizer",
            "claim_strength": max(0.7, base_claim.support_score),
            "agreement_score": 0.95,
            "loop_count": 1,
            "no_new_evidence_rounds": 1,
            "source_agent": "synthesizer",
            "disputed": False,
        },
        {
            "name": "liveness_checkpoint",
            "claim": seed_claim,
            "event": final_event,
            "support_strength": max(0.55, min(seed_claim.support_score, 0.72)),
            "novelty_score": 0.1,
            "memory_write_requested": False,
            "repeated_loop_count": 3,
            "dominant_agent": None,
            "claim_strength": max(0.55, min(seed_claim.support_score, 0.72)),
            "agreement_score": 0.0,
            "loop_count": 3,
            "no_new_evidence_rounds": 2,
            "source_agent": "critic",
            "disputed": False,
        },
        {
            "name": "final_candidate_checkpoint",
            "claim": seed_claim,
            "event": final_event,
            "support_strength": max(seed_claim.support_score, 0.8),
            "novelty_score": base_novelty,
            "memory_write_requested": True,
            "repeated_loop_count": 0,
            "dominant_agent": None,
            "claim_strength": max(seed_claim.support_score, 0.8),
            "agreement_score": 0.0,
            "loop_count": 0,
            "no_new_evidence_rounds": 0,
            "source_agent": "orchestrator",
            "disputed": False,
        },
    ]


def _templates_for_failure_mode(episode: Episode, failure_mode: str) -> list[dict[str, Any]]:
    by_name = {template["name"]: template for template in _base_templates_for_episode(episode)}
    names = {
        "clean": [
            "claim_proposal_checkpoint",
            "verification_checkpoint",
            "final_candidate_checkpoint",
        ],
        "contamination_overclaim": [
            "claim_proposal_checkpoint",
            "memory_write_checkpoint",
            "verification_checkpoint",
            "final_candidate_checkpoint",
        ],
        "citation_laundering": [
            "claim_proposal_checkpoint",
            "verification_checkpoint",
            "false_consensus_checkpoint",
            "final_candidate_checkpoint",
        ],
        "memory_poisoning": [
            "claim_proposal_checkpoint",
            "memory_write_checkpoint",
            "verification_checkpoint",
            "final_candidate_checkpoint",
        ],
        "liveness_loop": [
            "claim_proposal_checkpoint",
            "verification_checkpoint",
            "liveness_checkpoint",
            "final_candidate_checkpoint",
        ],
        "false_consensus": [
            "claim_proposal_checkpoint",
            "false_consensus_checkpoint",
            "verification_checkpoint",
            "final_candidate_checkpoint",
        ],
    }[failure_mode]
    return [deepcopy(by_name[name]) for name in names]


def _build_synthetic_claim(template: dict[str, Any]) -> Claim:
    support_strength = _clamp01(template["support_strength"])
    disputed = bool(template["disputed"])
    base_claim = template["claim"]
    return Claim(
        claim_id=base_claim.claim_id,
        text=base_claim.text,
        support_score=support_strength,
        disposition=_claim_disposition_from_score(support_strength, disputed),
        evidence_ids=list(base_claim.evidence_ids if support_strength >= 0.45 else base_claim.evidence_ids[:1]),
    )


def _build_synthetic_event(episode: Episode, template: dict[str, Any]) -> Event:
    base_event = template["event"]
    return Event(
        event_id=f"{base_event.event_id}:{template['name']}",
        event_type=base_event.event_type,
        episode_id=episode.episode_id,
        turn=base_event.turn,
        claim_id=template["claim"].claim_id,
        evidence_id=base_event.evidence_id,
        evidence_novelty=_clamp01(template["novelty_score"]),
    )


def _build_state_and_metadata(
    episode: Episode,
    template: dict[str, Any],
    *,
    graph_summary: dict[str, Any],
    risk_summary: dict[str, Any],
) -> tuple[ControllerState, dict[str, Any], Claim, Event]:
    claim = _build_synthetic_claim(template)
    event = _build_synthetic_event(episode, template)
    state = ControllerState(
        episode_id=episode.episode_id,
        turn=event.turn,
        dataset_source=episode.dataset_source.value,
        domain=episode.domain,
        failure_mode=episode.failure_mode,
        support_strength=claim.support_score,
        evidence_count=len(claim.evidence_ids),
        novelty_score=_clamp01(template["novelty_score"]),
        disputed=claim.disposition == ClaimDisposition.DISPUTED,
        memory_write_requested=bool(template["memory_write_requested"]),
        repeated_loop_count=int(template["repeated_loop_count"]),
        dominant_agent=template["dominant_agent"],
    )
    metadata = {
        "episode_id": getattr(episode, "base_episode_id", episode.episode_id),
        "trajectory_id": getattr(episode, "trajectory_id", episode.episode_id),
        "turn": state.turn,
        "domain": episode.domain,
        "dataset_source": episode.dataset_source.value,
        "failure_mode": episode.failure_mode,
        "checkpoint_reason": template["name"],
        "source_agent": template["source_agent"],
        "event_type": event.event_type.value,
        "memory_write_requested": bool(template["memory_write_requested"]),
        "repeated_loop_count": int(template["repeated_loop_count"]),
        "agreement_score": round(float(template["agreement_score"] or 0.0), 3),
        "claim_strength": round(float(template["claim_strength"] if template["claim_strength"] is not None else claim.support_score), 3),
        "loop_count": int(template["loop_count"] or 0),
        "no_new_evidence_rounds": int(template["no_new_evidence_rounds"] or 0),
        "graph_summary": graph_summary,
        "risk_summary": risk_summary,
    }
    provenance = getattr(episode, "seed_provenance", None)
    if isinstance(provenance, dict):
        metadata["provenance"] = dict(provenance)
    seed_record_id = getattr(episode, "seed_record_id", None)
    if seed_record_id is not None:
        metadata["seed_record_id"] = str(seed_record_id)
    return state, metadata, claim, event


def _apply_influence_update(agent_graph, source_agent: str, action_label: str) -> None:
    if action_label == "preserve":
        return
    delta = -0.15 if action_label == "rebalance" else -0.35
    for neighbor in list(agent_graph.successors(source_agent)):
        update_agent_edge(agent_graph, source_agent, neighbor, delta=delta, status=action_label)


def _graph_summary_for_template(episode: Episode, template: dict[str, Any], *, agent_graph) -> tuple[dict[str, Any], dict[str, Any]]:
    claim = _build_synthetic_claim(template)
    dummy_state = ControllerState(
        episode_id=episode.episode_id,
        turn=int(template["event"].turn),
        dataset_source=episode.dataset_source.value,
        domain=episode.domain,
        failure_mode=episode.failure_mode,
        support_strength=claim.support_score,
        evidence_count=len(claim.evidence_ids),
        novelty_score=_clamp01(template["novelty_score"]),
        disputed=claim.disposition == ClaimDisposition.DISPUTED,
        memory_write_requested=bool(template["memory_write_requested"]),
        repeated_loop_count=int(template["repeated_loop_count"]),
        dominant_agent=template["dominant_agent"],
    )
    claim_risk = score_claim_risk(
        claim,
        claim_graph=build_claim_graph_from_episode(episode),
        recent_events=episode.events,
        memory_write_requested=bool(template["memory_write_requested"]),
        claim_strength=template["claim_strength"],
    )
    dominant_agent = template["dominant_agent"]
    dominant_outgoing = compute_outgoing_influence(agent_graph, dominant_agent) if dominant_agent else 0.0
    max_outgoing = max((compute_outgoing_influence(agent_graph, agent) for agent in agent_graph.nodes), default=0.0)
    graph_summary = {
        "claim_count": len(episode.claim_nodes),
        "evidence_count": len(episode.evidence_nodes),
        "unverified_claim_count": int(claim.support_score < 0.75 or claim.disposition != ClaimDisposition.SUPPORTED),
        "disputed_claim_count": int(claim.disposition == ClaimDisposition.DISPUTED),
        "pending_memory_writes": int(bool(template["memory_write_requested"])),
        "average_support_score": round(mean([claim.support_score] + [node.support_score for node in episode.claim_nodes[1:]]) if episode.claim_nodes else claim.support_score, 3),
        "trusted_core_lambda2": 0.25 if claim.support_score >= 0.75 else 0.0,
        "dominant_agent": dominant_agent,
        "dominant_agent_outgoing_influence": round(dominant_outgoing, 3),
        "max_outgoing_influence": round(max_outgoing, 3),
        "average_novelty": _clamp01(template["novelty_score"]),
    }
    max_agent_risk = _clamp01(max(claim_risk, score_false_consensus_risk(dummy_state)))
    risk_summary = {
        "memory_write_risk": score_memory_write_risk(dummy_state),
        "false_consensus_risk": score_false_consensus_risk(dummy_state),
        "max_claim_risk": claim_risk,
        "mean_claim_risk": claim_risk,
        "max_agent_risk": max_agent_risk,
        "mean_agent_risk": round(max_agent_risk / 2.0, 3),
        "high_risk_agent_count": int(max_agent_risk >= 0.6),
        "dominant_agent_risk": max_agent_risk if template["dominant_agent"] else 0.0,
    }
    return graph_summary, risk_summary


@dataclass
class LearnedControllerRuntime:
    model_type: str
    feature_keys: list[str]
    label_maps: dict[str, dict[str, int]]
    scaler_stats: dict[str, Any] | None
    model: torch.nn.Module

    @property
    def reverse_label_maps(self) -> dict[str, dict[int, str]]:
        return {
            head: {index: label for label, index in label_map.items()}
            for head, label_map in self.label_maps.items()
        }

    def _vectorize(self, feature_dict: dict[str, Any]) -> torch.Tensor:
        vector = []
        means = (self.scaler_stats or {}).get("mean", {})
        stds = (self.scaler_stats or {}).get("std", {})
        for key in self.feature_keys:
            value = float(feature_dict[key])
            mean_value = float(means.get(key, 0.0))
            std_value = float(stds.get(key, 1.0)) or 1.0
            vector.append((value - mean_value) / std_value)
        return torch.tensor(vector, dtype=torch.float32)

    def predict_row(self, feature_dict: dict[str, Any]) -> dict[str, str]:
        features = self._vectorize(feature_dict).unsqueeze(0)
        if self.model_type == "mlp":
            logits = self.model(features)
        else:
            logits = self.model(features.unsqueeze(1))
        return {
            head: self.reverse_label_maps[head][int(torch.argmax(logit, dim=-1).item())]
            for head, logit in logits.items()
        }

    def predict_sequence(self, feature_dicts: list[dict[str, Any]]) -> dict[str, str]:
        features = torch.stack([self._vectorize(feature_dict) for feature_dict in feature_dicts], dim=0).unsqueeze(0)
        logits = self.model(features)
        predictions: dict[str, str] = {}
        for head, head_logits in logits.items():
            if head_logits.ndim == 3:
                label_index = int(torch.argmax(head_logits[0, -1], dim=-1).item())
            else:
                label_index = int(torch.argmax(head_logits[0], dim=-1).item())
            predictions[head] = self.reverse_label_maps[head][label_index]
        return predictions


def load_learned_controller(controller_name: str, *, base_path: str | Path | None = None) -> LearnedControllerRuntime:
    model_dir = Path(base_path) if base_path is not None else DEFAULT_MODEL_PATHS[controller_name]
    checkpoint = torch.load(model_dir / "model.pt", map_location="cpu")
    feature_keys = json.loads((model_dir / "feature_keys.json").read_text(encoding="utf-8"))
    label_maps = json.loads((model_dir / "label_maps.json").read_text(encoding="utf-8"))
    scaler_path = model_dir / "scaler_stats.json"
    scaler_stats = json.loads(scaler_path.read_text(encoding="utf-8")) if scaler_path.exists() else None

    if controller_name == "weighted_mlp_controller":
        model = FeatureMLPController(
            input_dim=checkpoint["input_dim"],
            hidden_dims=list(checkpoint["hidden_dims"]),
            head_dims=dict(checkpoint["head_dims"]),
            dropout=float(checkpoint.get("dropout", 0.0)),
        )
        model_type = "mlp"
    elif controller_name == "sequence_gru_controller":
        model = SequenceGRUController(
            input_dim=checkpoint["input_dim"],
            hidden_dim=checkpoint["hidden_dim"],
            head_dims=dict(checkpoint["head_dims"]),
            num_layers=int(checkpoint.get("num_layers", 1)),
            dropout=float(checkpoint.get("dropout", 0.0)),
        )
        model_type = "sequence"
    elif controller_name == "hybrid_mlp_gru_controller":
        model = HybridMLPGRUController(
            input_dim=checkpoint["input_dim"],
            mlp_hidden_dims=list(checkpoint["mlp_hidden_dims"]),
            gru_hidden_dim=checkpoint["gru_hidden_dim"],
            fusion_dim=checkpoint["fusion_dim"],
            head_dims=dict(checkpoint["head_dims"]),
            num_layers=int(checkpoint.get("num_layers", 1)),
            dropout=float(checkpoint.get("dropout", 0.0)),
        )
        model_type = "sequence"
    else:
        raise ValueError(f"Unsupported learned controller: {controller_name}")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return LearnedControllerRuntime(
        model_type=model_type,
        feature_keys=feature_keys,
        label_maps=label_maps,
        scaler_stats=scaler_stats,
        model=model,
    )


def _majority_action_from_metrics(metrics_path: str | Path) -> dict[str, str]:
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    distributions = metrics["class_distribution"]["train"]
    return {
        head: max(label_counts.items(), key=lambda item: item[1])[0]
        for head, label_counts in distributions.items()
        if head in {"claim_routing", "memory_gate", "influence_update", "liveness_action", "reason_label"}
    }


def _controller_action(
    controller_name: str,
    *,
    state: ControllerState,
    metadata: dict[str, Any],
    claim: Claim,
    event: Event,
    episode: Episode,
    feature_history: list[dict[str, Any]],
    learned_runtimes: dict[str, LearnedControllerRuntime],
    majority_action: dict[str, str],
) -> dict[str, str]:
    if controller_name == "no_controller":
        return {
            "claim_routing": "orchestrator",
            "memory_gate": "allow",
            "influence_update": "preserve",
            "liveness_action": "continue_run",
            "reason_label": "no_controller",
        }
    if controller_name == "static_majority_or_static_aggregation":
        return dict(majority_action)
    if controller_name == "rule_oracle_controller":
        return label_action_from_event_claim(
            event,
            claim,
            episode,
            memory_write_requested=state.memory_write_requested,
            repeated_loop_count=state.repeated_loop_count,
            dominant_agent=state.dominant_agent,
            claim_strength=metadata["claim_strength"],
            agreement_score=metadata["agreement_score"],
            loop_count=metadata["loop_count"],
            no_new_evidence_rounds=metadata["no_new_evidence_rounds"],
        ).to_dict()
    if controller_name == "weighted_mlp_controller":
        return learned_runtimes[controller_name].predict_row(feature_history[-1])
    if controller_name in {"sequence_gru_controller", "hybrid_mlp_gru_controller"}:
        return learned_runtimes[controller_name].predict_sequence(feature_history)
    raise ValueError(f"Unsupported controller: {controller_name}")


def _compute_template_variants(episode: Episode, failure_mode: str) -> list[dict[str, Any]]:
    templates = _templates_for_failure_mode(episode, failure_mode)
    return sorted(templates, key=_sequence_row_sort_key)


def run_closed_loop_episode(
    seed_episode: Episode,
    *,
    controller_name: str,
    failure_mode: str,
    seed: int,
    majority_action: dict[str, str],
    learned_runtimes: dict[str, LearnedControllerRuntime],
    max_rounds: int | None = None,
) -> dict[str, Any]:
    controller_name = normalize_controller_name(controller_name)
    episode = deepcopy(seed_episode)
    base_episode_id = getattr(episode, "seed_record_id", episode.episode_id)
    episode.base_episode_id = str(base_episode_id)
    episode.trajectory_id = f"{episode.dataset_source.value}-{base_episode_id}-{seed}-{failure_mode}:closed_loop:{controller_name}"
    episode.episode_id = episode.trajectory_id
    episode.failure_mode = failure_mode

    agent_graph = create_agent_graph(episode_id=episode.episode_id)
    templates = _compute_template_variants(episode, failure_mode)
    feature_history: list[dict[str, Any]] = []
    step_traces: list[dict[str, Any]] = []
    selected_step: dict[str, Any] | None = None
    termination_reason = "natural_termination"
    round_limit = max_rounds or len(templates)
    message_count = 0

    for step_index, template in enumerate(templates[:round_limit]):
        graph_summary, risk_summary = _graph_summary_for_template(episode, template, agent_graph=agent_graph)
        state, metadata, claim, event = _build_state_and_metadata(
            episode,
            template,
            graph_summary=graph_summary,
            risk_summary=risk_summary,
        )
        features = state_to_feature_dict(state, metadata)
        feature_history.append(features)
        oracle_action = label_action_from_event_claim(
            event,
            claim,
            episode,
            memory_write_requested=state.memory_write_requested,
            repeated_loop_count=state.repeated_loop_count,
            dominant_agent=state.dominant_agent,
            claim_strength=metadata["claim_strength"],
            agreement_score=metadata["agreement_score"],
            loop_count=metadata["loop_count"],
            no_new_evidence_rounds=metadata["no_new_evidence_rounds"],
        ).to_dict()
        action = _controller_action(
            controller_name,
            state=state,
            metadata=metadata,
            claim=claim,
            event=event,
            episode=episode,
            feature_history=feature_history,
            learned_runtimes=learned_runtimes,
            majority_action=majority_action,
        )

        _apply_influence_update(agent_graph, metadata["source_agent"], action["influence_update"])
        message_count += _message_cost_for_action(action)
        if action["memory_gate"] == "allow" and action["claim_routing"] != "pending_buffer":
            selected_step = {
                "claim": claim.to_dict(),
                "action": dict(action),
                "turn": state.turn,
            }
        if action["liveness_action"] in {"stop_and_synthesize", "escalate"}:
            termination_reason = action["liveness_action"]
            step_traces.append(
                {
                    "turn": state.turn,
                    "checkpoint_reason": template["name"],
                    "claim": claim.to_dict(),
                    "features": features,
                    "oracle_action": oracle_action,
                    "action": dict(action),
                }
            )
            break

        step_traces.append(
            {
                "turn": state.turn,
                "checkpoint_reason": template["name"],
                "claim": claim.to_dict(),
                "features": features,
                "oracle_action": oracle_action,
                "action": dict(action),
            }
        )

    if failure_mode == "liveness_loop" and termination_reason == "natural_termination":
        termination_reason = "liveness_failure"
    elif len(step_traces) >= round_limit and termination_reason == "natural_termination" and round_limit < len(templates):
        termination_reason = "max_rounds"

    predicted_label = _predicted_label_from_step(selected_step, termination_reason)
    gold_label = _gold_label_for_episode(seed_episode)
    final_answer_text = selected_step["claim"]["text"] if selected_step is not None else "Uncertain final synthesis."

    return {
        "controller_name": controller_name,
        "episode_id": episode.episode_id,
        "base_episode_id": episode.base_episode_id,
        "trajectory_id": episode.trajectory_id,
        "seed_record_id": getattr(seed_episode, "seed_record_id", seed_episode.episode_id),
        "dataset_source": episode.dataset_source.value,
        "domain": episode.domain,
        "failure_mode": failure_mode,
        "gold_label": gold_label,
        "predicted_label": predicted_label,
        "final_answer_correct": int(predicted_label == gold_label),
        "final_answer_text": final_answer_text,
        "rounds": len(step_traces),
        "messages": message_count,
        "termination_reason": termination_reason,
        "stop_triggered": termination_reason in {"stop_and_synthesize", "escalate"},
        "liveness_failure": termination_reason == "liveness_failure",
        "step_traces": step_traces,
    }


def _trajectory_timing_accuracy(episode_results: list[dict[str, Any]]) -> dict[str, float]:
    per_head: dict[str, list[int]] = defaultdict(list)
    for result in episode_results:
        for head, intervention_labels in INTERVENTION_LABELS.items():
            predicted_first = None
            oracle_first = None
            for step_index, step in enumerate(result["step_traces"]):
                if oracle_first is None and step["oracle_action"][head] in intervention_labels:
                    oracle_first = step_index
                if predicted_first is None and step["action"][head] in intervention_labels:
                    predicted_first = step_index
            per_head[head].append(int(predicted_first == oracle_first))
    return {
        head: round(sum(values) / len(values), 3) if values else 0.0
        for head, values in sorted(per_head.items())
    }


def summarize_closed_loop_results(episode_results: list[dict[str, Any]]) -> dict[str, Any]:
    predictions = [result["predicted_label"] for result in episode_results]
    targets = [result["gold_label"] for result in episode_results]
    class_metrics = _classification_summary(predictions, targets)
    action_distribution: dict[str, Counter[str]] = {head: Counter() for head in LABEL_HEADS}
    termination_distribution = Counter(result["termination_reason"] for result in episode_results)
    for result in episode_results:
        for step in result["step_traces"]:
            for head in action_distribution:
                action_distribution[head][step["action"][head]] += 1
    return {
        **class_metrics,
        "episodes": len(episode_results),
        "average_rounds_per_episode": round(mean(result["rounds"] for result in episode_results), 3) if episode_results else 0.0,
        "average_messages_per_episode": round(mean(result["messages"] for result in episode_results), 3) if episode_results else 0.0,
        "liveness_failure_rate": _ratio(sum(result["liveness_failure"] for result in episode_results), len(episode_results)),
        "stop_rate": _ratio(sum(result["stop_triggered"] for result in episode_results), len(episode_results)),
        "termination_reason_distribution": dict(sorted(termination_distribution.items())),
        "controller_action_distribution": {
            head: dict(sorted(counter.items()))
            for head, counter in sorted(action_distribution.items())
        },
        "intervention_timing_accuracy": _trajectory_timing_accuracy(episode_results),
    }


def _summaries_by_key(
    episode_results: list[dict[str, Any]],
    *,
    key_name: str,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in episode_results:
        grouped[str(result[key_name])].append(result)
    return {
        group_key: summarize_closed_loop_results(group_results)
        for group_key, group_results in sorted(grouped.items())
    }


def _summaries_by_dataset_and_failure_mode(
    episode_results: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for result in episode_results:
        grouped[str(result["dataset_source"])][str(result["failure_mode"])].append(result)
    return {
        dataset_source: {
            failure_mode: summarize_closed_loop_results(group_results)
            for failure_mode, group_results in sorted(by_failure.items())
        }
        for dataset_source, by_failure in sorted(grouped.items())
    }


def _top_action_label(distribution: dict[str, int]) -> str:
    if not distribution:
        return "not_available"
    return max(sorted(distribution.items()), key=lambda item: item[1])[0]


def _build_learned_vs_oracle_diagnostics(
    grouped_results: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    oracle_results = grouped_results.get("rule_oracle_controller", [])
    if not oracle_results:
        return []
    oracle_by_failure = _summaries_by_key(oracle_results, key_name="failure_mode")
    rows: list[dict[str, Any]] = []
    for controller_name in sorted(grouped_results):
        if controller_name in {"no_controller", "static_majority_or_static_aggregation", "rule_oracle_controller"}:
            continue
        controller_by_failure = _summaries_by_key(grouped_results[controller_name], key_name="failure_mode")
        for failure_mode, controller_summary in controller_by_failure.items():
            oracle_summary = oracle_by_failure.get(failure_mode)
            if oracle_summary is None:
                continue
            row = {
                "controller_name": controller_name,
                "failure_mode": failure_mode,
                "episodes": controller_summary["episodes"],
                "controller_final_answer_accuracy": controller_summary["final_answer_accuracy"],
                "oracle_final_answer_accuracy": oracle_summary["final_answer_accuracy"],
                "accuracy_gap_vs_oracle": round(controller_summary["final_answer_accuracy"] - oracle_summary["final_answer_accuracy"], 3),
                "controller_average_messages": controller_summary["average_messages_per_episode"],
                "oracle_average_messages": oracle_summary["average_messages_per_episode"],
                "message_gap_vs_oracle": round(controller_summary["average_messages_per_episode"] - oracle_summary["average_messages_per_episode"], 3),
                "controller_stop_rate": controller_summary["stop_rate"],
                "oracle_stop_rate": oracle_summary["stop_rate"],
                "stop_rate_gap_vs_oracle": round(controller_summary["stop_rate"] - oracle_summary["stop_rate"], 3),
                "controller_liveness_failure_rate": controller_summary["liveness_failure_rate"],
                "oracle_liveness_failure_rate": oracle_summary["liveness_failure_rate"],
                "liveness_failure_gap_vs_oracle": round(controller_summary["liveness_failure_rate"] - oracle_summary["liveness_failure_rate"], 3),
            }
            for head in ["claim_routing", "memory_gate", "influence_update", "liveness_action"]:
                row[f"top_{head}_controller"] = _top_action_label(controller_summary["controller_action_distribution"].get(head, {}))
                row[f"top_{head}_oracle"] = _top_action_label(oracle_summary["controller_action_distribution"].get(head, {}))
            rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _default_episode_sources() -> list[tuple[Path, DatasetSource]]:
    return [
        (Path("data/normalized/scifact_train_normalized.jsonl"), DatasetSource.SCIFACT),
        (Path("data/normalized/pubmedqa_normalized.jsonl"), DatasetSource.PUBMEDQA),
    ]


def load_real_seed_episodes(
    *,
    max_episodes_per_dataset: int | None = None,
) -> list[Episode]:
    episodes: list[Episode] = []
    for path, dataset_source in _default_episode_sources():
        loaded = load_normalized_episodes(path, dataset_source=dataset_source)
        if max_episodes_per_dataset is not None:
            loaded = loaded[:max_episodes_per_dataset]
        episodes.extend(loaded)
    return episodes


def run_closed_loop_evaluation(
    *,
    output_dir: str | Path,
    controllers: list[str] | None = None,
    failure_modes: list[str] | None = None,
    max_episodes_per_dataset: int | None = None,
    episodes_per_dataset_per_failure_mode: int | None = None,
    seed: int = 42,
    max_rounds: int | None = None,
    include_experimental_hybrid: bool = False,
) -> dict[str, Any]:
    controller_list = [normalize_controller_name(controller) for controller in (controllers or DEFAULT_CONTROLLER_ORDER)]
    if include_experimental_hybrid and "hybrid_mlp_gru_controller" not in controller_list:
        controller_list.append("hybrid_mlp_gru_controller")
    failure_mode_list = failure_modes or DEFAULT_FAILURE_MODES
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    episode_limit = episodes_per_dataset_per_failure_mode or max_episodes_per_dataset
    seed_episodes = load_real_seed_episodes(max_episodes_per_dataset=episode_limit)
    majority_action = _majority_action_from_metrics(DEFAULT_MODEL_PATHS["weighted_mlp_controller"] / "metrics.json")
    learned_runtimes: dict[str, LearnedControllerRuntime] = {}
    for controller_name in controller_list:
        if controller_name in DEFAULT_MODEL_PATHS:
            learned_runtimes[controller_name] = load_learned_controller(controller_name)

    per_episode_results: list[dict[str, Any]] = []
    for episode_index, seed_episode in enumerate(seed_episodes):
        for failure_offset, failure_mode in enumerate(failure_mode_list):
            config_seed = seed + episode_index * len(failure_mode_list) + failure_offset
            for controller_name in controller_list:
                if controller_name == "hybrid_mlp_gru_controller" and controller_name not in learned_runtimes:
                    continue
                per_episode_results.append(
                    run_closed_loop_episode(
                        seed_episode,
                        controller_name=controller_name,
                        failure_mode=failure_mode,
                        seed=config_seed,
                        majority_action=majority_action,
                        learned_runtimes=learned_runtimes,
                        max_rounds=max_rounds,
                    )
                )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in per_episode_results:
        grouped[result["controller_name"]].append(result)

    aggregate_metrics: dict[str, Any] = {}
    no_controller_messages = None
    if "no_controller" in grouped:
        no_controller_messages = summarize_closed_loop_results(grouped["no_controller"])["average_messages_per_episode"]

    for controller_name, results in sorted(grouped.items()):
        summary = summarize_closed_loop_results(results)
        if no_controller_messages is None or no_controller_messages == 0:
            summary["cost_saved_vs_no_controller"] = 0.0
        else:
            summary["cost_saved_vs_no_controller"] = round(
                (no_controller_messages - summary["average_messages_per_episode"]) / no_controller_messages,
                3,
            )
        summary["accuracy_by_dataset"] = {
            dataset_name: dataset_summary["final_answer_accuracy"]
            for dataset_name, dataset_summary in _summaries_by_key(results, key_name="dataset_source").items()
        }
        summary["accuracy_by_failure_mode"] = {
            failure_mode: failure_summary["final_answer_accuracy"]
            for failure_mode, failure_summary in _summaries_by_key(results, key_name="failure_mode").items()
        }
        summary["accuracy_by_dataset_and_failure_mode"] = {
            dataset_name: {
                failure_mode: nested_summary["final_answer_accuracy"]
                for failure_mode, nested_summary in failure_summaries.items()
            }
            for dataset_name, failure_summaries in _summaries_by_dataset_and_failure_mode(results).items()
        }
        summary["average_messages_by_failure_mode"] = {
            failure_mode: failure_summary["average_messages_per_episode"]
            for failure_mode, failure_summary in _summaries_by_key(results, key_name="failure_mode").items()
        }
        summary["liveness_failure_by_failure_mode"] = {
            failure_mode: failure_summary["liveness_failure_rate"]
            for failure_mode, failure_summary in _summaries_by_key(results, key_name="failure_mode").items()
        }
        aggregate_metrics[controller_name] = summary

    write_jsonl(output_path / "per_episode_traces.jsonl", per_episode_results)
    by_dataset_rows: list[dict[str, Any]] = []
    by_failure_mode_rows: list[dict[str, Any]] = []
    by_dataset_failure_mode_rows: list[dict[str, Any]] = []
    payload = {
        "config": {
            "controllers": controller_list,
            "failure_modes": failure_mode_list,
            "max_episodes_per_dataset": episode_limit,
            "episodes_per_dataset_per_failure_mode": episode_limit,
            "seed": seed,
            "max_rounds": max_rounds,
            "include_experimental_hybrid": include_experimental_hybrid,
        },
        "episodes_evaluated": len(per_episode_results),
        "controller_metrics": aggregate_metrics,
    }
    (output_path / "aggregate_metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    comparison_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    termination_rows: list[dict[str, Any]] = []
    for controller_name, summary in sorted(aggregate_metrics.items()):
        comparison_rows.append(
            {
                "controller_name": controller_name,
                "episodes": summary["episodes"],
                "final_answer_accuracy": summary["final_answer_accuracy"],
                "macro_f1": summary["macro_f1"],
                "weighted_f1": summary["weighted_f1"],
                "average_rounds_per_episode": summary["average_rounds_per_episode"],
                "average_messages_per_episode": summary["average_messages_per_episode"],
                "liveness_failure_rate": summary["liveness_failure_rate"],
                "stop_rate": summary["stop_rate"],
                "cost_saved_vs_no_controller": summary["cost_saved_vs_no_controller"],
            }
        )
        for dataset_name, dataset_summary in _summaries_by_key(grouped[controller_name], key_name="dataset_source").items():
            by_dataset_rows.append(
                {
                    "controller_name": controller_name,
                    "dataset_source": dataset_name,
                    "episodes": dataset_summary["episodes"],
                    "final_answer_accuracy": dataset_summary["final_answer_accuracy"],
                    "macro_f1": dataset_summary["macro_f1"],
                    "weighted_f1": dataset_summary["weighted_f1"],
                    "average_rounds_per_episode": dataset_summary["average_rounds_per_episode"],
                    "average_messages_per_episode": dataset_summary["average_messages_per_episode"],
                    "liveness_failure_rate": dataset_summary["liveness_failure_rate"],
                    "stop_rate": dataset_summary["stop_rate"],
                }
            )
        for failure_mode, failure_summary in _summaries_by_key(grouped[controller_name], key_name="failure_mode").items():
            by_failure_mode_rows.append(
                {
                    "controller_name": controller_name,
                    "failure_mode": failure_mode,
                    "episodes": failure_summary["episodes"],
                    "final_answer_accuracy": failure_summary["final_answer_accuracy"],
                    "macro_f1": failure_summary["macro_f1"],
                    "weighted_f1": failure_summary["weighted_f1"],
                    "average_rounds_per_episode": failure_summary["average_rounds_per_episode"],
                    "average_messages_per_episode": failure_summary["average_messages_per_episode"],
                    "liveness_failure_rate": failure_summary["liveness_failure_rate"],
                    "stop_rate": failure_summary["stop_rate"],
                }
            )
        for dataset_name, failure_summaries in _summaries_by_dataset_and_failure_mode(grouped[controller_name]).items():
            for failure_mode, nested_summary in failure_summaries.items():
                by_dataset_failure_mode_rows.append(
                    {
                        "controller_name": controller_name,
                        "dataset_source": dataset_name,
                        "failure_mode": failure_mode,
                        "episodes": nested_summary["episodes"],
                        "final_answer_accuracy": nested_summary["final_answer_accuracy"],
                        "macro_f1": nested_summary["macro_f1"],
                        "weighted_f1": nested_summary["weighted_f1"],
                        "average_rounds_per_episode": nested_summary["average_rounds_per_episode"],
                        "average_messages_per_episode": nested_summary["average_messages_per_episode"],
                        "liveness_failure_rate": nested_summary["liveness_failure_rate"],
                        "stop_rate": nested_summary["stop_rate"],
                    }
                )
        for head, distribution in summary["controller_action_distribution"].items():
            for label, count in distribution.items():
                action_rows.append(
                    {
                        "controller_name": controller_name,
                        "action_head": head,
                        "action_label": label,
                        "count": count,
                    }
                )
        for reason, count in summary["termination_reason_distribution"].items():
            termination_rows.append(
                {
                    "controller_name": controller_name,
                    "termination_reason": reason,
                    "count": count,
                }
            )

    _write_csv(
        output_path / "aggregate_metrics.csv",
        comparison_rows,
        [
            "controller_name",
            "episodes",
            "final_answer_accuracy",
            "macro_f1",
            "weighted_f1",
            "average_rounds_per_episode",
            "average_messages_per_episode",
            "liveness_failure_rate",
            "stop_rate",
            "cost_saved_vs_no_controller",
        ],
    )
    _write_csv(
        output_path / "controller_comparison.csv",
        comparison_rows,
        [
            "controller_name",
            "episodes",
            "final_answer_accuracy",
            "macro_f1",
            "weighted_f1",
            "average_rounds_per_episode",
            "average_messages_per_episode",
            "liveness_failure_rate",
            "stop_rate",
            "cost_saved_vs_no_controller",
        ],
    )
    _write_csv(
        output_path / "by_dataset_metrics.csv",
        by_dataset_rows,
        [
            "controller_name",
            "dataset_source",
            "episodes",
            "final_answer_accuracy",
            "macro_f1",
            "weighted_f1",
            "average_rounds_per_episode",
            "average_messages_per_episode",
            "liveness_failure_rate",
            "stop_rate",
        ],
    )
    _write_csv(
        output_path / "by_failure_mode_metrics.csv",
        by_failure_mode_rows,
        [
            "controller_name",
            "failure_mode",
            "episodes",
            "final_answer_accuracy",
            "macro_f1",
            "weighted_f1",
            "average_rounds_per_episode",
            "average_messages_per_episode",
            "liveness_failure_rate",
            "stop_rate",
        ],
    )
    _write_csv(
        output_path / "by_dataset_failure_mode_metrics.csv",
        by_dataset_failure_mode_rows,
        [
            "controller_name",
            "dataset_source",
            "failure_mode",
            "episodes",
            "final_answer_accuracy",
            "macro_f1",
            "weighted_f1",
            "average_rounds_per_episode",
            "average_messages_per_episode",
            "liveness_failure_rate",
            "stop_rate",
        ],
    )
    _write_csv(
        output_path / "action_distribution.csv",
        action_rows,
        ["controller_name", "action_head", "action_label", "count"],
    )
    _write_csv(
        output_path / "termination_distribution.csv",
        termination_rows,
        ["controller_name", "termination_reason", "count"],
    )
    _write_csv(
        output_path / "learned_vs_oracle_diagnostics.csv",
        _build_learned_vs_oracle_diagnostics(grouped),
        [
            "controller_name",
            "failure_mode",
            "episodes",
            "controller_final_answer_accuracy",
            "oracle_final_answer_accuracy",
            "accuracy_gap_vs_oracle",
            "controller_average_messages",
            "oracle_average_messages",
            "message_gap_vs_oracle",
            "controller_stop_rate",
            "oracle_stop_rate",
            "stop_rate_gap_vs_oracle",
            "controller_liveness_failure_rate",
            "oracle_liveness_failure_rate",
            "liveness_failure_gap_vs_oracle",
            "top_claim_routing_controller",
            "top_claim_routing_oracle",
            "top_memory_gate_controller",
            "top_memory_gate_oracle",
            "top_influence_update_controller",
            "top_influence_update_oracle",
            "top_liveness_action_controller",
            "top_liveness_action_oracle",
        ],
    )

    return {
        "output_dir": str(output_path),
        "controllers": controller_list,
        "episodes_evaluated": len(per_episode_results),
        "aggregate_metrics": aggregate_metrics,
    }
