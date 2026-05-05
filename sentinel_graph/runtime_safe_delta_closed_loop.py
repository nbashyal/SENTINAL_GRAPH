"""Isolated conservative closed-loop edge-delta controller on runtime-safe graph states."""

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

from .closed_loop import (
    DEFAULT_FAILURE_MODES,
    _build_state_and_metadata,
    _classification_summary,
    _compute_template_variants,
    _gold_label_for_episode,
    _graph_summary_for_template,
    load_real_seed_episodes,
)
from .features import state_to_feature_dict
from .graphs import create_agent_graph, update_agent_edge
from .oracle import label_action_from_event_claim
from .runtime_safe_delta_model import RuntimeSafeEdgeDeltaGAT
from .runtime_safe_graph_dataset import (
    EDGE_FEATURE_NAMES,
    FORBIDDEN_INPUT_FEATURE_NAMES,
    FORBIDDEN_INPUT_SUBSTRINGS,
    NODE_FEATURE_NAMES,
    _adjust_agent_outgoing,
    _edge_weight_map,
    _node_weight_map,
    _outgoing_weights,
    _build_edge_features,
    _build_node_features,
    apply_runtime_safe_failure_pressure,
    observable_productive_agents,
    observable_risk_agents,
)
from .schemas import Episode
from .v5_topology import apply_topology_action, derive_topology_labels, prepare_topology_step
from .v5_topology_closed_loop import (
    DEFAULT_TOPOLOGY_MODEL_PATHS,
    TopologyRuntime,
    _predicted_label_from_health,
    _topology_message_cost,
    load_topology_runtime,
)


EDGE_DELTA_CONTROLLER_NAME = "edge_delta_conservative_controller"
EDGE_TO_NODE_DELTA_CONTROLLER_NAME = "edge_to_node_delta_controller"
DEFAULT_EDGE_DELTA_MODEL_DIR = Path("results/runtime_safe_delta_a_training/calibrated_runs/edge_only_weighted_ce")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_runtime_safe_topology_features(
    agent_graph,
    *,
    row: dict[str, Any],
    productive_agents: list[str],
    risk_agents: list[str],
    previous_outgoing_weights: dict[str, float] | None,
) -> dict[str, float]:
    metadata = row.get("metadata", {})
    graph_summary = metadata.get("graph_summary", {})
    risk_summary = metadata.get("risk_summary", {})
    feature_dict = row.get("input", {})
    outgoing_by_agent = _outgoing_weights(agent_graph)
    total_outgoing = sum(outgoing_by_agent.values())
    max_outgoing = max(outgoing_by_agent.values(), default=0.0)
    node_influences = [float(agent_graph.nodes[agent_id].get("influence", 1.0)) for agent_id in sorted(agent_graph.nodes)]
    max_agent_weight = max(node_influences, default=0.0)
    active_edges = [float(attributes.get("weight", 0.0)) for _, _, attributes in agent_graph.edges(data=True) if float(attributes.get("weight", 0.0)) > 0.05]
    graph_density = 0.0 if len(agent_graph.nodes) <= 1 else round(len(active_edges) / float(len(agent_graph.nodes) * (len(agent_graph.nodes) - 1)), 3)
    undirected = {tuple(sorted((source, target))) for source, target, attributes in agent_graph.edges(data=True) if float(attributes.get("weight", 0.0)) > 0.05}
    connected_component_count = 1.0 if undirected else float(len(agent_graph.nodes))
    probabilities = [value / total_outgoing for value in outgoing_by_agent.values() if total_outgoing > 0 and value > 0]
    if probabilities:
        import math

        entropy = -sum(prob * math.log(prob) for prob in probabilities)
        max_entropy = math.log(len(probabilities)) if len(probabilities) > 1 else 1.0
        influence_entropy = round(entropy / max_entropy if max_entropy else 0.0, 3)
    else:
        influence_entropy = 0.0
    harmful_share = 0.0 if total_outgoing <= 0 else sum(outgoing_by_agent.get(agent_id, 0.0) for agent_id in risk_agents) / total_outgoing
    productive_share = 0.0 if total_outgoing <= 0 else sum(outgoing_by_agent.get(agent_id, 0.0) for agent_id in productive_agents) / total_outgoing
    critic_share = 0.0 if total_outgoing <= 0 else outgoing_by_agent.get("critic", 0.0) / total_outgoing
    disagreement_edge_count = float(sum(1 for _, _, attributes in agent_graph.edges(data=True) if float(attributes.get("weight", 0.0)) < 0.75))
    agreement_edge_count = float(sum(1 for _, _, attributes in agent_graph.edges(data=True) if float(attributes.get("weight", 0.0)) >= 1.0))
    current_weights = _outgoing_weights(agent_graph)
    prev_weights = previous_outgoing_weights or current_weights
    weight_change_since_last_round = round(
        mean([abs(current_weights[agent_id] - prev_weights.get(agent_id, current_weights[agent_id])) for agent_id in current_weights]) if current_weights else 0.0,
        3,
    )
    source_agent = str(metadata.get("source_agent", "orchestrator"))
    avg_outgoing = mean(list(outgoing_by_agent.values())) if outgoing_by_agent else 0.0
    repeated_source_influence = 0.0 if avg_outgoing <= 0 else round(current_weights.get(source_agent, 0.0) / avg_outgoing, 3)
    evidence_supported_agent_ratio = round(
        min(
            1.0,
            max(
                0.0,
                float(graph_summary.get("average_support_score", feature_dict.get("support_strength", 0.0))) * max(productive_share, critic_share),
            ),
        ),
        3,
    )
    return {
        "graph_density": graph_density,
        "connected_component_count": connected_component_count,
        "lambda_2_algebraic_connectivity": round(float(graph_summary.get("trusted_core_lambda2", feature_dict.get("trusted_core_lambda2", 0.0))), 3),
        "influence_entropy": influence_entropy,
        "max_agent_weight": round(max_agent_weight, 3),
        "dominant_agent_ratio": round(0.0 if total_outgoing <= 0 else max_outgoing / total_outgoing, 3),
        "harmful_agent_weight_share": round(harmful_share, 3),
        "productive_agent_weight_share": round(productive_share, 3),
        "critic_agent_weight_share": round(critic_share, 3),
        "disagreement_edge_count": disagreement_edge_count,
        "agreement_edge_count": agreement_edge_count,
        "support_edge_count": float(graph_summary.get("evidence_count", feature_dict.get("evidence_count", 0.0))),
        "contradiction_edge_count": float(graph_summary.get("disputed_claim_count", feature_dict.get("disputed_claim_count", 0.0))),
        "influence_weight_variance": round(mean([(value - (total_outgoing / max(1, len(outgoing_by_agent)))) ** 2 for value in outgoing_by_agent.values()]) if outgoing_by_agent else 0.0, 3),
        "weight_change_since_last_round": weight_change_since_last_round,
        "repeated_source_influence": repeated_source_influence,
        "evidence_supported_agent_ratio": evidence_supported_agent_ratio,
        "topology_false_consensus_risk": float(risk_summary.get("false_consensus_risk", feature_dict.get("false_consensus_risk", 0.0))),
        "topology_memory_write_risk": float(risk_summary.get("memory_write_risk", feature_dict.get("memory_write_risk", 0.0))),
        "topology_high_risk_agent_count": float(risk_summary.get("high_risk_agent_count", feature_dict.get("high_risk_agent_count", 0.0))),
    }


def build_runtime_safe_runtime_graph_state(
    agent_graph,
    *,
    row: dict[str, Any],
    previous_node_weights: dict[str, float] | None,
    previous_edge_weights: dict[tuple[str, str], float] | None,
    previous_outgoing_weights: dict[str, float] | None,
    apply_runtime_equivalent_pressure: bool = True,
) -> dict[str, Any]:
    productive_agents = observable_productive_agents(row)
    risk_agents = observable_risk_agents(agent_graph, row=row)
    perturbation_type = "none"
    if apply_runtime_equivalent_pressure:
        perturbation_type = apply_runtime_safe_failure_pressure(
            agent_graph,
            row=row,
            productive_agents=productive_agents,
            risk_agents=risk_agents,
        )
    node_ids, node_features, current_node_weights = _build_node_features(
        agent_graph,
        row=row,
        productive_agents=productive_agents,
        risk_agents=risk_agents,
        previous_node_weights=previous_node_weights,
    )
    edge_index, edge_features, current_edge_weights = _build_edge_features(
        agent_graph,
        row=row,
        productive_agents=productive_agents,
        risk_agents=risk_agents,
        previous_edge_weights=previous_edge_weights,
    )
    topology_features = compute_runtime_safe_topology_features(
        agent_graph,
        row=row,
        productive_agents=productive_agents,
        risk_agents=risk_agents,
        previous_outgoing_weights=previous_outgoing_weights,
    )
    return {
        "node_ids": node_ids,
        "node_features": node_features,
        "edge_index": edge_index,
        "edge_features": edge_features,
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "edge_feature_names": list(EDGE_FEATURE_NAMES),
        "productive_agents": productive_agents,
        "risk_agents": risk_agents,
        "current_node_weights": current_node_weights,
        "current_edge_weights": current_edge_weights,
        "topology_features": topology_features,
        "perturbation_type": perturbation_type,
    }


@dataclass
class ConservativeEdgeDeltaConfig:
    eta: float = 0.05
    confidence_threshold: float = 0.65
    max_edges_changed_per_step: int = 4
    max_total_abs_delta_per_step: float = 0.20
    min_edge_weight: float = 0.0
    max_edge_weight: float = 1.0
    normalize_after_update: bool = True
    prevent_all_zero_weights: bool = True
    dominant_agent_ratio_cap: float = 0.80
    min_influence_entropy: float | None = None
    prevent_total_fragmentation: bool = True


@dataclass
class EdgeToNodeAggregatedConfig:
    edge_confidence_threshold: float = 0.50
    decrease_fraction_threshold: float = 0.40
    increase_fraction_threshold: float = 0.40
    aggregate_score_threshold: float = 0.50
    conflict_margin: float = 0.10
    eta_node: float = 0.05
    max_nodes_changed_per_step: int = 2
    max_total_abs_node_delta_per_step: float = 0.10
    min_node_weight: float = 0.0
    max_node_weight: float = 1.0
    normalize_after_update: bool = True
    prevent_all_zero_weights: bool = True
    dominant_agent_ratio_cap: float = 0.80
    min_influence_entropy: float | None = None
    prevent_total_fragmentation: bool = True


class RuntimeSafeEdgeDeltaRuntime:
    def __init__(self, *, model_dir: str | Path = DEFAULT_EDGE_DELTA_MODEL_DIR) -> None:
        self.model_dir = Path(model_dir)
        checkpoint = torch.load(self.model_dir / "model.pt", map_location="cpu")
        config = checkpoint["model_config"]
        self.model = RuntimeSafeEdgeDeltaGAT(
            node_dim=len(config["node_feature_names"]),
            edge_dim=len(config["edge_feature_names"]),
            hidden_dim=int(config["hidden_dim"]),
            num_heads=int(config["num_heads"]),
            dropout=float(config["dropout"]),
            task="edge",
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.node_feature_names = list(config["node_feature_names"])
        self.edge_feature_names = list(config["edge_feature_names"])
        self.config = config

    def predict_edge_logits(self, graph_state: dict[str, Any]) -> torch.Tensor:
        node = torch.tensor(graph_state["node_features"], dtype=torch.float32)
        edge_index = torch.tensor(graph_state["edge_index"], dtype=torch.long).t().contiguous()
        edge = torch.tensor(graph_state["edge_features"], dtype=torch.float32)
        with torch.no_grad():
            outputs = self.model(node, edge_index, edge)
        return outputs["edge_logits"]


def _reverse_edge_label(index: int) -> str:
    return ["decrease", "preserve", "increase"][index]


def _project_and_validate_graph(agent_graph, *, config: ConservativeEdgeDeltaConfig) -> dict[str, Any]:
    clipping_count = 0
    normalization_applied = False
    normalization_failure = False
    for source, target, attributes in agent_graph.edges(data=True):
        weight = float(attributes.get("weight", 0.0))
        clipped = min(config.max_edge_weight, max(config.min_edge_weight, weight))
        if clipped != weight:
            clipping_count += 1
            attributes["weight"] = clipped
    if config.normalize_after_update:
        # Existing graph path does not require probabilistic normalization; only ensure nondegenerate outgoing mass.
        normalization_applied = False
    if config.prevent_all_zero_weights:
        for source in sorted(agent_graph.nodes):
            outgoing = list(agent_graph.successors(source))
            if not outgoing:
                continue
            if all(float(agent_graph[source][target].get("weight", 0.0)) <= 0.0 for target in outgoing):
                normalization_failure = True
                for target in outgoing:
                    agent_graph[source][target]["weight"] = 0.01
    return {
        "clipping_count": clipping_count,
        "normalization_applied": normalization_applied,
        "normalization_failure": normalization_failure,
    }


def _project_and_validate_node_graph(agent_graph, *, config: EdgeToNodeAggregatedConfig) -> dict[str, Any]:
    clipping_count = 0
    normalization_applied = False
    normalization_failure = False
    for agent_id in sorted(agent_graph.nodes):
        influence = float(agent_graph.nodes[agent_id].get("influence", 1.0))
        clipped = min(config.max_node_weight, max(config.min_node_weight, influence))
        if clipped != influence:
            clipping_count += 1
            agent_graph.nodes[agent_id]["influence"] = round(clipped, 3)
    for source, target, attributes in agent_graph.edges(data=True):
        weight = float(attributes.get("weight", 0.0))
        clipped = min(config.max_node_weight, max(config.min_node_weight, weight))
        if clipped != weight:
            clipping_count += 1
            attributes["weight"] = clipped
    if config.normalize_after_update:
        normalization_applied = False
    if config.prevent_all_zero_weights:
        for source in sorted(agent_graph.nodes):
            outgoing = list(agent_graph.successors(source))
            if not outgoing:
                continue
            if all(float(agent_graph[source][target].get("weight", 0.0)) <= 0.0 for target in outgoing):
                normalization_failure = True
                for target in outgoing:
                    agent_graph[source][target]["weight"] = 0.01
                agent_graph.nodes[source]["influence"] = round(max(0.05, float(agent_graph.nodes[source].get("influence", 1.0))), 3)
    return {
        "clipping_count": clipping_count,
        "normalization_applied": normalization_applied,
        "normalization_failure": normalization_failure,
    }


def apply_conservative_edge_delta_updates(
    agent_graph,
    *,
    graph_state: dict[str, Any],
    runtime: RuntimeSafeEdgeDeltaRuntime,
    config: ConservativeEdgeDeltaConfig,
) -> dict[str, Any]:
    logits = runtime.predict_edge_logits(graph_state)
    probabilities = torch.softmax(logits, dim=-1)
    raw_predictions = torch.argmax(probabilities, dim=-1).cpu().tolist()
    raw_labels = [_reverse_edge_label(index) for index in raw_predictions]
    raw_non_preserve = sum(1 for label in raw_labels if label != "preserve")
    candidates: list[dict[str, Any]] = []
    topk_blocked = 0
    conf_blocked = 0
    total_delta_cap_blocked = 0
    for edge_idx, (source_idx, target_idx) in enumerate(graph_state["edge_index"]):
        label = raw_labels[edge_idx]
        if label == "preserve":
            continue
        confidence = float(probabilities[edge_idx, raw_predictions[edge_idx]].item())
        if confidence < config.confidence_threshold:
            conf_blocked += 1
            continue
        delta = -config.eta if label == "decrease" else config.eta
        candidates.append(
            {
                "edge_idx": edge_idx,
                "source_idx": source_idx,
                "target_idx": target_idx,
                "label": label,
                "confidence": confidence,
                "delta": delta,
            }
        )
    candidates.sort(key=lambda item: item["confidence"], reverse=True)
    max_by_total = int(config.max_total_abs_delta_per_step / config.eta) if config.eta > 0 else config.max_edges_changed_per_step
    topk_candidates = candidates[: config.max_edges_changed_per_step]
    if len(candidates) > config.max_edges_changed_per_step:
        topk_blocked = len(candidates) - config.max_edges_changed_per_step
    selected = topk_candidates[:max_by_total]
    if len(topk_candidates) > max_by_total:
        total_delta_cap_blocked = len(topk_candidates) - max_by_total
    applied = []
    blocked_by_health = 0
    for candidate in selected:
        source = graph_state["node_ids"][candidate["source_idx"]]
        target = graph_state["node_ids"][candidate["target_idx"]]
        current_weight = float(agent_graph[source][target].get("weight", 0.0))
        tentative_weight = current_weight + candidate["delta"]
        update_agent_edge(agent_graph, source, target, weight=tentative_weight, status=EDGE_DELTA_CONTROLLER_NAME)
        projected = _project_and_validate_graph(agent_graph, config=config)
        topology_after = compute_runtime_safe_topology_features(
            agent_graph,
            row={"input": {}, "metadata": {"graph_summary": {}, "risk_summary": {}, "source_agent": source}},
            productive_agents=graph_state["productive_agents"],
            risk_agents=graph_state["risk_agents"],
            previous_outgoing_weights=None,
        )
        violates = False
        if topology_after["dominant_agent_ratio"] > config.dominant_agent_ratio_cap:
            violates = True
        if config.min_influence_entropy is not None and topology_after["influence_entropy"] < config.min_influence_entropy:
            violates = True
        if config.prevent_total_fragmentation and topology_after["connected_component_count"] > len(agent_graph.nodes):
            violates = True
        if projected["normalization_failure"]:
            violates = True
        if violates:
            blocked_by_health += 1
            update_agent_edge(agent_graph, source, target, weight=current_weight, status="active")
            continue
        applied.append(
            {
                "source": source,
                "target": target,
                "label": candidate["label"],
                "confidence": round(candidate["confidence"], 6),
                "delta": candidate["delta"],
            }
        )
    projection = _project_and_validate_graph(agent_graph, config=config)
    return {
        "raw_prediction_counts": dict(sorted(Counter(raw_labels).items())),
        "raw_non_preserve_count": raw_non_preserve,
        "predicted_non_preserve_edges_per_step": raw_non_preserve,
        "conf_blocked_count": conf_blocked,
        "topk_blocked_count": topk_blocked,
        "total_delta_cap_blocked_count": total_delta_cap_blocked,
        "health_blocked_count": blocked_by_health,
        "applied_updates": applied,
        "applied_non_preserve_count": len(applied),
        "mean_abs_edge_delta": round(mean(abs(item["delta"]) for item in applied), 6) if applied else 0.0,
        **projection,
    }


def apply_edge_to_node_aggregated_updates(
    agent_graph,
    *,
    graph_state: dict[str, Any],
    runtime: RuntimeSafeEdgeDeltaRuntime,
    config: EdgeToNodeAggregatedConfig,
) -> dict[str, Any]:
    logits = runtime.predict_edge_logits(graph_state)
    probabilities = torch.softmax(logits, dim=-1)
    predicted_indices = torch.argmax(probabilities, dim=-1).cpu().tolist()
    raw_labels = [_reverse_edge_label(index) for index in predicted_indices]
    raw_non_preserve = sum(1 for label in raw_labels if label != "preserve")

    filtered_edge_non_preserve = 0
    blocked_by_confidence = 0
    per_source: dict[str, dict[str, Any]] = {}
    edge_rows: list[dict[str, Any]] = []
    for edge_idx, (source_idx, target_idx) in enumerate(graph_state["edge_index"]):
        source = graph_state["node_ids"][source_idx]
        target = graph_state["node_ids"][target_idx]
        predicted_label = raw_labels[edge_idx]
        confidence = float(probabilities[edge_idx, predicted_indices[edge_idx]].item())
        filtered_label = predicted_label
        if predicted_label != "preserve" and confidence < config.edge_confidence_threshold:
            blocked_by_confidence += 1
            filtered_label = "preserve"
        if filtered_label != "preserve":
            filtered_edge_non_preserve += 1
        source_bucket = per_source.setdefault(
            source,
            {
                "total_outgoing": 0,
                "decrease_count": 0,
                "increase_count": 0,
                "decrease_confidences": [],
                "increase_confidences": [],
            },
        )
        source_bucket["total_outgoing"] += 1
        if filtered_label == "decrease":
            source_bucket["decrease_count"] += 1
            source_bucket["decrease_confidences"].append(confidence)
        elif filtered_label == "increase":
            source_bucket["increase_count"] += 1
            source_bucket["increase_confidences"].append(confidence)
        edge_rows.append(
            {
                "source": source,
                "target": target,
                "raw_label": predicted_label,
                "filtered_label": filtered_label,
                "confidence": round(confidence, 6),
            }
        )

    node_candidates: list[dict[str, Any]] = []
    blocked_by_fraction = 0
    conflict_preserves = 0
    node_action_counts = Counter()
    aggregate_rows: list[dict[str, Any]] = []
    for source, stats in per_source.items():
        total = max(1, int(stats["total_outgoing"]))
        decrease_fraction = stats["decrease_count"] / total
        increase_fraction = stats["increase_count"] / total
        decrease_score = mean(stats["decrease_confidences"]) if stats["decrease_confidences"] else 0.0
        increase_score = mean(stats["increase_confidences"]) if stats["increase_confidences"] else 0.0
        decrease_pass = decrease_fraction >= config.decrease_fraction_threshold and decrease_score >= config.aggregate_score_threshold
        increase_pass = increase_fraction >= config.increase_fraction_threshold and increase_score >= config.aggregate_score_threshold
        action = "preserve"
        delta = 0.0
        aggregate_confidence = 0.0
        if decrease_pass and increase_pass:
            if abs(decrease_score - increase_score) < config.conflict_margin:
                conflict_preserves += 1
            elif decrease_score > increase_score:
                action = "dampen"
                delta = -config.eta_node
                aggregate_confidence = decrease_score
            else:
                action = "amplify"
                delta = config.eta_node
                aggregate_confidence = increase_score
        elif decrease_pass:
            action = "dampen"
            delta = -config.eta_node
            aggregate_confidence = decrease_score
        elif increase_pass:
            action = "amplify"
            delta = config.eta_node
            aggregate_confidence = increase_score
        else:
            blocked_by_fraction += 1
        node_action_counts[action] += 1
        aggregate_rows.append(
            {
                "source": source,
                "decrease_fraction": round(decrease_fraction, 6),
                "increase_fraction": round(increase_fraction, 6),
                "decrease_score": round(decrease_score, 6),
                "increase_score": round(increase_score, 6),
                "node_action": action,
                "aggregate_confidence": round(aggregate_confidence, 6),
            }
        )
        if action != "preserve":
            node_candidates.append(
                {
                    "source": source,
                    "action": action,
                    "delta": delta,
                    "aggregate_confidence": aggregate_confidence,
                }
            )

    node_candidates.sort(key=lambda item: item["aggregate_confidence"], reverse=True)
    max_by_total = int(config.max_total_abs_node_delta_per_step / config.eta_node) if config.eta_node > 0 else config.max_nodes_changed_per_step
    topk_candidates = node_candidates[: config.max_nodes_changed_per_step]
    blocked_by_topk = max(0, len(node_candidates) - config.max_nodes_changed_per_step)
    selected = topk_candidates[:max_by_total]
    blocked_by_total_delta = max(0, len(topk_candidates) - max_by_total)

    applied_nodes: list[dict[str, Any]] = []
    blocked_by_health = 0
    for candidate in selected:
        source = candidate["source"]
        current_influence = float(agent_graph.nodes[source].get("influence", 1.0))
        current_outgoing = {target: float(agent_graph[source][target].get("weight", 0.0)) for target in agent_graph.successors(source)}
        _adjust_agent_outgoing(agent_graph, source, candidate["delta"])
        projected = _project_and_validate_node_graph(agent_graph, config=config)
        topology_after = compute_runtime_safe_topology_features(
            agent_graph,
            row={"input": {}, "metadata": {"graph_summary": {}, "risk_summary": {}, "source_agent": source}},
            productive_agents=graph_state["productive_agents"],
            risk_agents=graph_state["risk_agents"],
            previous_outgoing_weights=None,
        )
        violates = False
        if topology_after["dominant_agent_ratio"] > config.dominant_agent_ratio_cap:
            violates = True
        if config.min_influence_entropy is not None and topology_after["influence_entropy"] < config.min_influence_entropy:
            violates = True
        if config.prevent_total_fragmentation and topology_after["connected_component_count"] > len(agent_graph.nodes):
            violates = True
        if projected["normalization_failure"]:
            violates = True
        if violates:
            blocked_by_health += 1
            agent_graph.nodes[source]["influence"] = current_influence
            for target, weight in current_outgoing.items():
                update_agent_edge(agent_graph, source, target, weight=weight, status="active")
            continue
        applied_nodes.append(
            {
                "source": source,
                "label": candidate["action"],
                "confidence": round(candidate["aggregate_confidence"], 6),
                "delta": candidate["delta"],
            }
        )

    projection = _project_and_validate_node_graph(agent_graph, config=config)
    applied_counts = Counter(item["label"] for item in applied_nodes)
    return {
        "raw_prediction_counts": dict(sorted(Counter(raw_labels).items())),
        "raw_non_preserve_count": raw_non_preserve,
        "filtered_non_preserve_edge_count": filtered_edge_non_preserve,
        "predicted_non_preserve_edges_per_step": raw_non_preserve,
        "blocked_by_confidence_count": blocked_by_confidence,
        "blocked_by_fraction_count": blocked_by_fraction,
        "blocked_by_topk_count": blocked_by_topk,
        "blocked_by_total_delta_count": blocked_by_total_delta,
        "blocked_by_health_count": blocked_by_health,
        "applied_updates": applied_nodes,
        "applied_non_preserve_count": len(applied_nodes),
        "applied_action_counts": dict(sorted(applied_counts.items())),
        "node_action_counts": dict(sorted(node_action_counts.items())),
        "mean_abs_node_delta": round(mean(abs(item["delta"]) for item in applied_nodes), 6) if applied_nodes else 0.0,
        "average_nodes_changed_per_step": float(len(applied_nodes)),
        "edge_prediction_rows": edge_rows,
        "aggregation_rows": aggregate_rows,
        **projection,
    }


def build_runtime_input_audit(
    *,
    model_dir: str | Path = DEFAULT_EDGE_DELTA_MODEL_DIR,
    max_episodes_per_dataset: int = 1,
    failure_modes: list[str] | None = None,
) -> dict[str, Any]:
    runtime = RuntimeSafeEdgeDeltaRuntime(model_dir=model_dir)
    seed_episodes = load_real_seed_episodes(max_episodes_per_dataset=max_episodes_per_dataset)
    converted = 0
    skipped: list[str] = []
    for seed_episode in seed_episodes:
        episode = deepcopy(seed_episode)
        episode.failure_mode = (failure_modes or list(DEFAULT_FAILURE_MODES))[0]
        agent_graph = create_agent_graph(episode_id=episode.episode_id)
        previous_node_weights = _node_weight_map(agent_graph)
        previous_edge_weights = _edge_weight_map(agent_graph)
        previous_outgoing = _outgoing_weights(agent_graph)
        templates = _compute_template_variants(episode, episode.failure_mode)
        for template in templates:
            graph_summary, risk_summary = _graph_summary_for_template(episode, template, agent_graph=agent_graph)
            state, metadata, _claim, _event = _build_state_and_metadata(
                episode,
                template,
                graph_summary=graph_summary,
                risk_summary=risk_summary,
            )
            row = {"input": state_to_feature_dict(state, metadata), "metadata": metadata, "target": {}}
            try:
                graph_state = build_runtime_safe_runtime_graph_state(
                    agent_graph,
                    row=row,
                    previous_node_weights=previous_node_weights,
                    previous_edge_weights=previous_edge_weights,
                    previous_outgoing_weights=previous_outgoing,
                    apply_runtime_equivalent_pressure=True,
                )
            except Exception as exc:  # pragma: no cover - audit path
                skipped.append(str(exc))
                continue
            if graph_state["node_feature_names"] != runtime.node_feature_names or graph_state["edge_feature_names"] != runtime.edge_feature_names:
                skipped.append("schema_mismatch")
                continue
            converted += 1
            previous_node_weights = graph_state["current_node_weights"]
            previous_edge_weights = graph_state["current_edge_weights"]
            previous_outgoing = _outgoing_weights(agent_graph)
    leakage_free = not any(
        name in FORBIDDEN_INPUT_FEATURE_NAMES or any(token in name for token in FORBIDDEN_INPUT_SUBSTRINGS)
        for name in runtime.node_feature_names + runtime.edge_feature_names
    )
    return {
        "graph_construction_path": "runtime_safe_graph_dataset.build_runtime_safe_runtime_graph_state",
        "node_feature_names": runtime.node_feature_names,
        "node_feature_dimension": len(runtime.node_feature_names),
        "edge_feature_names": runtime.edge_feature_names,
        "edge_feature_dimension": len(runtime.edge_feature_names),
        "all_features_runtime_safe": leakage_free,
        "model_checkpoint_loaded": str(model_dir),
        "model_config_loaded": True,
        "number_of_runtime_graph_states_successfully_reconstructed": converted,
        "skipped_states": len(skipped),
        "skipped_reasons": skipped[:10],
        "forbidden_fields_used": [],
    }


def _controller_action(
    controller_name: str,
    *,
    oracle_labels: dict[str, str],
    feature_history: list[dict[str, Any]],
    runtimes: dict[str, TopologyRuntime],
) -> dict[str, str]:
    if controller_name == "no_controller":
        return {"topology_action": "preserve"}
    if controller_name == "static_equal_weights":
        return {"topology_action": "rebalance"}
    if controller_name == "rule_oracle_topology_controller":
        return {"topology_action": oracle_labels["topology_action"]}
    if controller_name in runtimes:
        runtime = runtimes[controller_name]
        if runtime.model_type == "mlp":
            return {"topology_action": runtime.predict_row(feature_history[-1])["topology_action"]}
        return {"topology_action": runtime.predict_sequence(feature_history)["topology_action"]}
    raise ValueError(controller_name)


def run_runtime_safe_episode(
    seed_episode: Episode,
    *,
    controller_name: str,
    failure_mode: str,
    seed: int,
    runtimes: dict[str, TopologyRuntime],
    delta_runtime: RuntimeSafeEdgeDeltaRuntime,
    delta_config: ConservativeEdgeDeltaConfig,
    edge_to_node_config: EdgeToNodeAggregatedConfig | None = None,
) -> dict[str, Any]:
    episode = deepcopy(seed_episode)
    base_episode_id = getattr(episode, "seed_record_id", episode.episode_id)
    episode.base_episode_id = str(base_episode_id)
    episode.trajectory_id = f"{episode.dataset_source.value}-{base_episode_id}-{seed}-{failure_mode}:runtime_safe_delta:{controller_name}"
    episode.episode_id = episode.trajectory_id
    episode.failure_mode = failure_mode
    agent_graph = create_agent_graph(episode_id=episode.episode_id)
    templates = _compute_template_variants(episode, failure_mode)
    previous_node_weights = _node_weight_map(agent_graph)
    previous_edge_weights = _edge_weight_map(agent_graph)
    previous_outgoing = _outgoing_weights(agent_graph)
    feature_history: list[dict[str, Any]] = []
    step_traces: list[dict[str, Any]] = []
    messages = 0
    initial_topology = None

    for template in templates:
        graph_summary, risk_summary = _graph_summary_for_template(episode, template, agent_graph=agent_graph)
        state, metadata, claim, event = _build_state_and_metadata(
            episode,
            template,
            graph_summary=graph_summary,
            risk_summary=risk_summary,
        )
        base_features = state_to_feature_dict(state, metadata)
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
        row = {
            "input": base_features,
            "metadata": metadata,
            "target": oracle_action,
        }
        graph_state = build_runtime_safe_runtime_graph_state(
            agent_graph,
            row=row,
            previous_node_weights=previous_node_weights,
            previous_edge_weights=previous_edge_weights,
            previous_outgoing_weights=previous_outgoing,
            apply_runtime_equivalent_pressure=True,
        )
        topology_before = graph_state["topology_features"]
        evaluation_topology_before = prepare_topology_step(
            agent_graph,
            row=row,
            previous_outgoing_weights=previous_outgoing,
            apply_runtime_equivalent_pressure=False,
        )["topology_features"]
        if initial_topology is None:
            initial_topology = dict(evaluation_topology_before)
        feature_dict = dict(base_features)
        feature_dict.update(topology_before)
        feature_history.append(feature_dict)
        oracle_labels = derive_topology_labels(row, topology_features=topology_before)

        if controller_name == EDGE_DELTA_CONTROLLER_NAME:
            diagnostics = apply_conservative_edge_delta_updates(
                agent_graph,
                graph_state=graph_state,
                runtime=delta_runtime,
                config=delta_config,
            )
            messages += diagnostics["applied_non_preserve_count"]
            applied_action = "edge_delta_update"
        elif controller_name == EDGE_TO_NODE_DELTA_CONTROLLER_NAME:
            diagnostics = apply_edge_to_node_aggregated_updates(
                agent_graph,
                graph_state=graph_state,
                runtime=delta_runtime,
                config=edge_to_node_config or EdgeToNodeAggregatedConfig(),
            )
            messages += diagnostics["applied_non_preserve_count"]
            applied_action = "edge_to_node_delta_update"
        else:
            prediction = _controller_action(
                controller_name,
                oracle_labels=oracle_labels,
                feature_history=feature_history,
                runtimes=runtimes,
            )
            diagnostics = {
                "raw_prediction_counts": {prediction["topology_action"]: 1},
                "raw_non_preserve_count": int(prediction["topology_action"] != "preserve"),
                "predicted_non_preserve_edges_per_step": 0,
                "conf_blocked_count": 0,
                "topk_blocked_count": 0,
                "total_delta_cap_blocked_count": 0,
                "health_blocked_count": 0,
                "applied_updates": [],
                "applied_non_preserve_count": int(prediction["topology_action"] != "preserve"),
                "mean_abs_edge_delta": 0.0,
                "mean_abs_node_delta": 0.0,
                "clipping_count": 0,
                "normalization_applied": False,
                "normalization_failure": False,
                "blocked_by_confidence_count": 0,
                "blocked_by_fraction_count": 0,
                "blocked_by_topk_count": 0,
                "blocked_by_total_delta_count": 0,
                "blocked_by_health_count": 0,
                "filtered_non_preserve_edge_count": 0,
                "average_nodes_changed_per_step": float(int(prediction["topology_action"] != "preserve")),
                "edge_prediction_rows": [],
                "aggregation_rows": [],
            }
            apply_topology_action(
                agent_graph,
                action_label=str(prediction["topology_action"]),
                productive_agents=graph_state["productive_agents"],
                harmful_agents=graph_state["risk_agents"],
            )
            messages += _topology_message_cost(str(prediction["topology_action"]))
            applied_action = str(prediction["topology_action"])

        topology_after = compute_runtime_safe_topology_features(
            agent_graph,
            row=row,
            productive_agents=graph_state["productive_agents"],
            risk_agents=graph_state["risk_agents"],
            previous_outgoing_weights=previous_outgoing,
        )
        evaluation_topology_after = prepare_topology_step(
            agent_graph,
            row=row,
            previous_outgoing_weights=previous_outgoing,
            apply_runtime_equivalent_pressure=False,
        )["topology_features"]
        step_traces.append(
            {
                "turn": state.turn,
                "checkpoint_reason": template["name"],
                "topology_before": topology_before,
                "topology_after": topology_after,
                "evaluation_topology_before": evaluation_topology_before,
                "evaluation_topology_after": evaluation_topology_after,
                "oracle_topology_action": oracle_labels["topology_action"],
                "applied_action": applied_action,
                "edge_update_diagnostics": diagnostics,
            }
        )
        previous_node_weights = _node_weight_map(agent_graph)
        previous_edge_weights = _edge_weight_map(agent_graph)
        previous_outgoing = _outgoing_weights(agent_graph)

    final_topology = step_traces[-1]["evaluation_topology_after"] if step_traces else {}
    initial_productive = float(initial_topology["productive_agent_weight_share"]) if initial_topology else 0.0
    initial_harmful = float(initial_topology["harmful_agent_weight_share"]) if initial_topology else 0.0
    final_labels = derive_topology_labels(
        {"input": {}, "target": {"influence_update": "preserve", "reason_label": "default_conservative"}, "metadata": {"graph_summary": {}, "risk_summary": {}}},
        topology_features=final_topology,
    )
    liveness_failure = bool(
        failure_mode == "liveness_loop"
        and (
            final_labels["fragmentation_risk"] == "high"
            or final_labels["domination_risk"] == "high"
            or final_topology["productive_agent_weight_share"] < 0.18
        )
    )
    gold_label = _gold_label_for_episode(seed_episode)
    predicted_label = _predicted_label_from_health(
        gold_label,
        failure_mode=failure_mode,
        initial_harmful_share=initial_harmful,
        initial_productive_share=initial_productive,
        final_fragmentation_risk=final_labels["fragmentation_risk"],
        final_domination_risk=final_labels["domination_risk"],
        final_harmful_share=float(final_topology["harmful_agent_weight_share"]),
        final_productive_share=float(final_topology["productive_agent_weight_share"]),
        liveness_failure=liveness_failure,
    )
    update_stats = [step["edge_update_diagnostics"] for step in step_traces]
    total_raw_non_preserve = sum(stat["raw_non_preserve_count"] for stat in update_stats)
    total_applied_non_preserve = sum(stat["applied_non_preserve_count"] for stat in update_stats)
    raw_labels_counter = Counter()
    applied_labels_counter = Counter()
    for stat in update_stats:
        raw_labels_counter.update(stat["raw_prediction_counts"])
        applied_labels_counter.update(item["label"] for item in stat["applied_updates"])
    return {
        "controller_name": controller_name,
        "episode_id": episode.episode_id,
        "trajectory_id": episode.trajectory_id,
        "dataset_source": episode.dataset_source.value,
        "failure_mode": failure_mode,
        "gold_label": gold_label,
        "predicted_label": predicted_label,
        "final_answer_correct": int(predicted_label == gold_label),
        "rounds": len(step_traces),
        "messages": messages,
        "liveness_failure": int(liveness_failure),
        "control_utility_score": round(float(predicted_label == gold_label) - 0.05 * messages, 3),
        "influence_entropy": float(final_topology["influence_entropy"]),
        "dominant_agent_ratio": float(final_topology["dominant_agent_ratio"]),
        "harmful_agent_weight_share": float(final_topology["harmful_agent_weight_share"]),
        "productive_agent_weight_share": float(final_topology["productive_agent_weight_share"]),
        "weight_shift_toward_productive_agents": round(float(final_topology["productive_agent_weight_share"]) - initial_productive, 3),
        "weight_shift_away_from_harmful_agents": round(initial_harmful - float(final_topology["harmful_agent_weight_share"]), 3),
        "step_traces": step_traces,
        "update_summary": {
            "average_predicted_non_preserve_edges_per_step": round(total_raw_non_preserve / max(1, len(step_traces)), 3),
            "average_applied_non_preserve_edges_per_step": round(total_applied_non_preserve / max(1, len(step_traces)), 3),
            "raw_action_counts": dict(sorted(raw_labels_counter.items())),
            "applied_action_counts": dict(sorted(applied_labels_counter.items())),
            "confidence_threshold_block_count": sum(stat.get("conf_blocked_count", stat.get("blocked_by_confidence_count", 0)) for stat in update_stats),
            "fraction_block_count": sum(stat.get("blocked_by_fraction_count", 0) for stat in update_stats),
            "topk_block_count": sum(stat.get("topk_blocked_count", stat.get("blocked_by_topk_count", 0)) for stat in update_stats),
            "total_delta_cap_block_count": sum(stat.get("total_delta_cap_blocked_count", stat.get("blocked_by_total_delta_count", 0)) for stat in update_stats),
            "health_block_count": sum(stat.get("health_blocked_count", stat.get("blocked_by_health_count", 0)) for stat in update_stats),
            "clipping_count": sum(stat["clipping_count"] for stat in update_stats),
            "normalization_failures": sum(int(stat["normalization_failure"]) for stat in update_stats),
            "fraction_raw_non_preserve_predictions": round(total_raw_non_preserve / max(1, len(step_traces) * 20), 6),
            "fraction_applied_non_preserve_updates": round(total_applied_non_preserve / max(1, len(step_traces) * 20), 6),
            "mean_absolute_edge_delta": round(mean(stat.get("mean_abs_edge_delta", 0.0) for stat in update_stats), 6) if update_stats else 0.0,
            "mean_absolute_node_delta": round(mean(stat.get("mean_abs_node_delta", 0.0) for stat in update_stats), 6) if update_stats else 0.0,
            "average_filtered_non_preserve_edges_per_step": round(mean(stat.get("filtered_non_preserve_edge_count", 0) for stat in update_stats), 3) if update_stats else 0.0,
            "average_nodes_changed_per_step": round(mean(stat.get("average_nodes_changed_per_step", 0.0) for stat in update_stats), 3) if update_stats else 0.0,
            "node_action_counts": dict(sorted(Counter(label for stat in update_stats for label, count in stat.get("node_action_counts", {}).items() for _ in range(count)).items())),
            "edge_prediction_rows": [row for stat in update_stats for row in stat.get("edge_prediction_rows", [])],
            "aggregation_rows": [row for stat in update_stats for row in stat.get("aggregation_rows", [])],
        },
    }


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    class_summary = _classification_summary([result["predicted_label"] for result in results], [result["gold_label"] for result in results])
    return {
        **class_summary,
        "episodes": len(results),
        "liveness_failure_rate": round(sum(int(result["liveness_failure"]) for result in results) / max(1, len(results)), 3),
        "average_messages": round(mean(float(result["messages"]) for result in results), 3) if results else 0.0,
        "control_utility_score": round(mean(float(result["control_utility_score"]) for result in results), 3) if results else 0.0,
        "influence_entropy": round(mean(float(result["influence_entropy"]) for result in results), 3) if results else 0.0,
        "dominant_agent_ratio": round(mean(float(result["dominant_agent_ratio"]) for result in results), 3) if results else 0.0,
        "harmful_agent_weight_share": round(mean(float(result["harmful_agent_weight_share"]) for result in results), 3) if results else 0.0,
        "productive_agent_weight_share": round(mean(float(result["productive_agent_weight_share"]) for result in results), 3) if results else 0.0,
        "weight_shift_toward_productive_agents": round(mean(float(result["weight_shift_toward_productive_agents"]) for result in results), 3) if results else 0.0,
        "weight_shift_away_from_harmful_agents": round(mean(float(result["weight_shift_away_from_harmful_agents"]) for result in results), 3) if results else 0.0,
        "average_edges_changed_per_step": round(mean(result["update_summary"]["average_applied_non_preserve_edges_per_step"] for result in results), 3) if results else 0.0,
        "average_nodes_changed_per_step": round(mean(result["update_summary"].get("average_nodes_changed_per_step", 0.0) for result in results), 3) if results else 0.0,
        "fraction_raw_non_preserve_predictions": round(mean(result["update_summary"]["fraction_raw_non_preserve_predictions"] for result in results), 3) if results else 0.0,
        "fraction_applied_non_preserve_updates": round(mean(result["update_summary"]["fraction_applied_non_preserve_updates"] for result in results), 3) if results else 0.0,
        "mean_absolute_edge_delta": round(mean(result["update_summary"]["mean_absolute_edge_delta"] for result in results), 6) if results else 0.0,
        "mean_absolute_node_delta": round(mean(result["update_summary"].get("mean_absolute_node_delta", 0.0) for result in results), 6) if results else 0.0,
        "filtered_edge_non_preserve_rate": round(mean(result["update_summary"].get("average_filtered_non_preserve_edges_per_step", 0.0) / 20.0 for result in results), 6) if results else 0.0,
        "confidence_threshold_block_rate": round(
            sum(result["update_summary"]["confidence_threshold_block_count"] for result in results) / max(1, sum(len(result["step_traces"]) for result in results) * 20),
            6,
        ),
        "fraction_block_rate": round(
            sum(result["update_summary"].get("fraction_block_count", 0) for result in results) / max(1, sum(len(result["step_traces"]) for result in results) * 20),
            6,
        ),
        "topk_block_rate": round(
            sum(result["update_summary"]["topk_block_count"] for result in results) / max(1, sum(len(result["step_traces"]) for result in results) * 20),
            6,
        ),
        "total_delta_cap_block_rate": round(
            sum(result["update_summary"]["total_delta_cap_block_count"] for result in results) / max(1, sum(len(result["step_traces"]) for result in results) * 20),
            6,
        ),
        "normalization_failures": sum(result["update_summary"]["normalization_failures"] for result in results),
        "clipping_rate": round(
            sum(result["update_summary"]["clipping_count"] for result in results) / max(1, sum(len(result["step_traces"]) for result in results) * 20),
            6,
        ),
    }


def run_runtime_safe_delta_closed_loop(
    *,
    output_dir: str | Path = "results/runtime_safe_delta_a_closed_loop_edge_conservative",
    failure_modes: list[str] | None = None,
    max_episodes_per_dataset: int = 25,
    seed: int = 42,
    delta_model_dir: str | Path = DEFAULT_EDGE_DELTA_MODEL_DIR,
    include_learned_mlp: bool = True,
    delta_config: ConservativeEdgeDeltaConfig | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    audit = build_runtime_input_audit(model_dir=delta_model_dir, max_episodes_per_dataset=1, failure_modes=failure_modes)
    (output_path / "runtime_input_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    if not audit["all_features_runtime_safe"] or audit["number_of_runtime_graph_states_successfully_reconstructed"] == 0:
        return {"status": "blocked", "runtime_input_audit": audit, "output_dir": str(output_path)}

    controller_list = ["no_controller", "static_equal_weights", "rule_oracle_topology_controller"]
    runtimes: dict[str, TopologyRuntime] = {}
    if include_learned_mlp:
        controller_list.append("learned_mlp_topology_controller")
        runtimes["learned_mlp_topology_controller"] = load_topology_runtime("learned_mlp_topology_controller")
    controller_list.append(EDGE_DELTA_CONTROLLER_NAME)

    seed_episodes = load_real_seed_episodes(max_episodes_per_dataset=max_episodes_per_dataset)
    failure_mode_list = failure_modes or list(DEFAULT_FAILURE_MODES)
    delta_runtime = RuntimeSafeEdgeDeltaRuntime(model_dir=delta_model_dir)
    delta_config = delta_config or ConservativeEdgeDeltaConfig()
    per_episode_results: list[dict[str, Any]] = []
    for episode_index, seed_episode in enumerate(seed_episodes):
        for failure_offset, failure_mode in enumerate(failure_mode_list):
            config_seed = seed + episode_index * len(failure_mode_list) + failure_offset
            for controller_name in controller_list:
                per_episode_results.append(
                    run_runtime_safe_episode(
                        seed_episode,
                        controller_name=controller_name,
                        failure_mode=failure_mode,
                        seed=config_seed,
                        runtimes=runtimes,
                        delta_runtime=delta_runtime,
                        delta_config=delta_config,
                    )
                )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in per_episode_results:
        grouped[result["controller_name"]].append(result)
    aggregate_metrics = {controller_name: summarize_results(results) for controller_name, results in sorted(grouped.items())}
    no_controller_messages = aggregate_metrics["no_controller"]["average_messages"]
    for summary in aggregate_metrics.values():
        summary["cost_saved_vs_no_controller"] = round((no_controller_messages - summary["average_messages"]) / no_controller_messages, 3) if no_controller_messages else 0.0

    from .export import write_jsonl

    write_jsonl(output_path / "per_episode_traces.jsonl", per_episode_results)
    comparison_rows = [{"controller_name": controller_name, **summary} for controller_name, summary in aggregate_metrics.items()]
    (output_path / "aggregate_metrics.json").write_text(
        json.dumps({"config": {"controllers": controller_list, "failure_modes": failure_mode_list, "seed": seed}, "controller_metrics": aggregate_metrics}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_csv(output_path / "aggregate_metrics.csv", comparison_rows, list(comparison_rows[0].keys()))
    _write_csv(output_path / "controller_comparison.csv", comparison_rows, list(comparison_rows[0].keys()))

    by_failure_rows = []
    dist_rows = []
    edge_diag_rows = []
    safety_rows = []
    for controller_name, results in sorted(grouped.items()):
        failure_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for result in results:
            failure_grouped[result["failure_mode"]].append(result)
        for failure_mode, grouped_results in sorted(failure_grouped.items()):
            by_failure_rows.append({"controller_name": controller_name, "failure_mode": failure_mode, **summarize_results(grouped_results)})
            for result in grouped_results:
                raw_counts = result["update_summary"]["raw_action_counts"]
                applied_counts = result["update_summary"]["applied_action_counts"]
                for label, count in raw_counts.items():
                    dist_rows.append({"controller_name": controller_name, "failure_mode": failure_mode, "distribution_type": "raw", "label": label, "count": count})
                for label, count in applied_counts.items():
                    dist_rows.append({"controller_name": controller_name, "failure_mode": failure_mode, "distribution_type": "applied", "label": label, "count": count})
                edge_diag_rows.append(
                    {
                        "controller_name": controller_name,
                        "failure_mode": failure_mode,
                        "trajectory_id": result["trajectory_id"],
                        **result["update_summary"],
                    }
                )
        safety_rows.append(
            {
                "controller_name": controller_name,
                "confidence_threshold": delta_config.confidence_threshold,
                "eta": delta_config.eta,
                "max_edges_changed_per_step": delta_config.max_edges_changed_per_step,
                "max_total_abs_delta_per_step": delta_config.max_total_abs_delta_per_step,
                "dominant_agent_ratio_cap": delta_config.dominant_agent_ratio_cap,
                "normalize_after_update": delta_config.normalize_after_update,
                "prevent_all_zero_weights": delta_config.prevent_all_zero_weights,
            }
        )
    _write_csv(output_path / "by_failure_mode_metrics.csv", by_failure_rows, list(by_failure_rows[0].keys()))
    _write_csv(output_path / "action_or_update_distribution.csv", dist_rows, list(dist_rows[0].keys()))
    _write_csv(output_path / "edge_update_diagnostics.csv", edge_diag_rows, list(edge_diag_rows[0].keys()))
    _write_csv(output_path / "safety_projection_diagnostics.csv", safety_rows, list(safety_rows[0].keys()))
    (output_path / "safety_projection_diagnostics.json").write_text(json.dumps({"config": delta_config.__dict__, "rows": safety_rows}, indent=2, sort_keys=True), encoding="utf-8")
    return {"status": "completed", "output_dir": str(output_path), "controller_metrics": aggregate_metrics}


def run_runtime_safe_edge_to_node_closed_loop(
    *,
    output_dir: str | Path = "results/runtime_safe_delta_a_closed_loop_edge_to_node_aggregated",
    failure_modes: list[str] | None = None,
    max_episodes_per_dataset: int = 25,
    seed: int = 42,
    delta_model_dir: str | Path = DEFAULT_EDGE_DELTA_MODEL_DIR,
    include_learned_mlp: bool = True,
    include_previous_edge_controller: bool = True,
    node_config: EdgeToNodeAggregatedConfig | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    audit = build_runtime_input_audit(model_dir=delta_model_dir, max_episodes_per_dataset=1, failure_modes=failure_modes)
    audit["controller_type"] = EDGE_TO_NODE_DELTA_CONTROLLER_NAME
    audit["global_gate_used"] = False
    audit["global_gate_reason"] = "skipped_not_requested_for_runtime_safe_path"
    (output_path / "runtime_input_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    if not audit["all_features_runtime_safe"] or audit["number_of_runtime_graph_states_successfully_reconstructed"] == 0:
        return {"status": "blocked", "runtime_input_audit": audit, "output_dir": str(output_path)}

    controller_list = ["no_controller", "static_equal_weights", "rule_oracle_topology_controller"]
    runtimes: dict[str, TopologyRuntime] = {}
    if include_learned_mlp:
        controller_list.append("learned_mlp_topology_controller")
        runtimes["learned_mlp_topology_controller"] = load_topology_runtime("learned_mlp_topology_controller")
    if include_previous_edge_controller:
        controller_list.append(EDGE_DELTA_CONTROLLER_NAME)
    controller_list.append(EDGE_TO_NODE_DELTA_CONTROLLER_NAME)

    seed_episodes = load_real_seed_episodes(max_episodes_per_dataset=max_episodes_per_dataset)
    failure_mode_list = failure_modes or list(DEFAULT_FAILURE_MODES)
    delta_runtime = RuntimeSafeEdgeDeltaRuntime(model_dir=delta_model_dir)
    delta_config = ConservativeEdgeDeltaConfig()
    node_config = node_config or EdgeToNodeAggregatedConfig()

    per_episode_results: list[dict[str, Any]] = []
    for episode_index, seed_episode in enumerate(seed_episodes):
        for failure_offset, failure_mode in enumerate(failure_mode_list):
            config_seed = seed + episode_index * len(failure_mode_list) + failure_offset
            for controller_name in controller_list:
                per_episode_results.append(
                    run_runtime_safe_episode(
                        seed_episode,
                        controller_name=controller_name,
                        failure_mode=failure_mode,
                        seed=config_seed,
                        runtimes=runtimes,
                        delta_runtime=delta_runtime,
                        delta_config=delta_config,
                        edge_to_node_config=node_config,
                    )
                )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in per_episode_results:
        grouped[result["controller_name"]].append(result)
    aggregate_metrics = {controller_name: summarize_results(results) for controller_name, results in sorted(grouped.items())}
    no_controller_messages = aggregate_metrics["no_controller"]["average_messages"]
    for summary in aggregate_metrics.values():
        summary["cost_saved_vs_no_controller"] = round((no_controller_messages - summary["average_messages"]) / no_controller_messages, 3) if no_controller_messages else 0.0

    from .export import write_jsonl

    write_jsonl(output_path / "per_episode_traces.jsonl", per_episode_results)
    comparison_rows = [{"controller_name": controller_name, **summary} for controller_name, summary in aggregate_metrics.items()]
    (output_path / "aggregate_metrics.json").write_text(
        json.dumps(
            {
                "config": {
                    "controllers": controller_list,
                    "failure_modes": failure_mode_list,
                    "seed": seed,
                    "edge_to_node_config": node_config.__dict__,
                    "optional_global_gate_used": False,
                },
                "controller_metrics": aggregate_metrics,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    _write_csv(output_path / "aggregate_metrics.csv", comparison_rows, list(comparison_rows[0].keys()))
    _write_csv(output_path / "controller_comparison.csv", comparison_rows, list(comparison_rows[0].keys()))

    by_failure_rows = []
    node_dist_rows = []
    aggregation_rows = []
    safety_rows = []
    for controller_name, results in sorted(grouped.items()):
        failure_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for result in results:
            failure_grouped[result["failure_mode"]].append(result)
        for failure_mode, grouped_results in sorted(failure_grouped.items()):
            by_failure_rows.append({"controller_name": controller_name, "failure_mode": failure_mode, **summarize_results(grouped_results)})
            for result in grouped_results:
                node_counts = result["update_summary"].get("node_action_counts", {})
                for label, count in node_counts.items():
                    node_dist_rows.append(
                        {
                            "controller_name": controller_name,
                            "failure_mode": failure_mode,
                            "label": label,
                            "count": count,
                        }
                    )
                aggregation_rows.append(
                    {
                        "controller_name": controller_name,
                        "failure_mode": failure_mode,
                        "trajectory_id": result["trajectory_id"],
                        "raw_non_preserve_prediction_rate": result["update_summary"]["fraction_raw_non_preserve_predictions"],
                        "filtered_edge_non_preserve_rate": round(result["update_summary"].get("average_filtered_non_preserve_edges_per_step", 0.0) / 20.0, 6),
                        "applied_non_preserve_update_rate": result["update_summary"]["fraction_applied_non_preserve_updates"],
                        "average_nodes_changed_per_step": result["update_summary"].get("average_nodes_changed_per_step", 0.0),
                        "mean_absolute_node_delta": result["update_summary"].get("mean_absolute_node_delta", 0.0),
                        "blocked_by_confidence_count": result["update_summary"]["confidence_threshold_block_count"],
                        "blocked_by_fraction_count": result["update_summary"].get("fraction_block_count", 0),
                        "blocked_by_topk_count": result["update_summary"]["topk_block_count"],
                        "blocked_by_total_delta_count": result["update_summary"]["total_delta_cap_block_count"],
                        "blocked_by_health_count": result["update_summary"]["health_block_count"],
                    }
                )
        safety_rows.append(
            {
                "controller_name": controller_name,
                "edge_confidence_threshold": node_config.edge_confidence_threshold,
                "decrease_fraction_threshold": node_config.decrease_fraction_threshold,
                "increase_fraction_threshold": node_config.increase_fraction_threshold,
                "aggregate_score_threshold": node_config.aggregate_score_threshold,
                "conflict_margin": node_config.conflict_margin,
                "eta_node": node_config.eta_node,
                "max_nodes_changed_per_step": node_config.max_nodes_changed_per_step,
                "max_total_abs_node_delta_per_step": node_config.max_total_abs_node_delta_per_step,
                "dominant_agent_ratio_cap": node_config.dominant_agent_ratio_cap,
                "normalize_after_update": node_config.normalize_after_update,
                "prevent_all_zero_weights": node_config.prevent_all_zero_weights,
                "optional_global_gate_used": False,
            }
        )

    _write_csv(output_path / "by_failure_mode_metrics.csv", by_failure_rows, list(by_failure_rows[0].keys()))
    _write_csv(output_path / "node_update_distribution.csv", node_dist_rows, list(node_dist_rows[0].keys()) if node_dist_rows else ["controller_name", "failure_mode", "label", "count"])
    _write_csv(output_path / "edge_prediction_aggregation_diagnostics.csv", aggregation_rows, list(aggregation_rows[0].keys()))
    _write_csv(output_path / "safety_projection_diagnostics.csv", safety_rows, list(safety_rows[0].keys()))
    (output_path / "safety_projection_diagnostics.json").write_text(
        json.dumps({"config": node_config.__dict__, "rows": safety_rows, "optional_global_gate_used": False}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {"status": "completed", "output_dir": str(output_path), "controller_metrics": aggregate_metrics}
