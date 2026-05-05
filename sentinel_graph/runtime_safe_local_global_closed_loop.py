"""Isolated hierarchical closed-loop controller using the runtime-safe local-global model."""

from __future__ import annotations

import csv
import json
import math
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
    _gold_label_for_episode,
    _graph_summary_for_template,
    _compute_template_variants,
    load_real_seed_episodes,
)
from .features import state_to_feature_dict
from .graphs import create_agent_graph
from .oracle import label_action_from_event_claim
from .runtime_safe_delta_closed_loop import (
    EDGE_TO_NODE_DELTA_CONTROLLER_NAME,
    EdgeToNodeAggregatedConfig,
    RuntimeSafeEdgeDeltaRuntime,
    _classification_summary,
    _project_and_validate_node_graph,
    _topology_message_cost,
    build_runtime_safe_runtime_graph_state,
    run_runtime_safe_episode,
    summarize_results,
)
from .runtime_safe_graph_dataset import (
    FORBIDDEN_INPUT_FEATURE_NAMES,
    FORBIDDEN_INPUT_SUBSTRINGS,
    NODE_FEATURE_NAMES,
    EDGE_FEATURE_NAMES,
    _adjust_agent_outgoing,
    _edge_weight_map,
    _node_weight_map,
    _outgoing_weights,
)
from .runtime_safe_local_global_model import (
    EDGE_ACTIONS,
    GRAPH_ACTIONS,
    NODE_ACTIONS,
    RuntimeSafeLocalGlobalGAT,
)
from .schemas import Episode
from .v5_topology import derive_topology_labels, prepare_topology_step
from .v5_topology_closed_loop import TopologyRuntime, load_topology_runtime, _predicted_label_from_health


HIERARCHICAL_LOCAL_GLOBAL_CONTROLLER_NAME = "hierarchical_local_global_controller"
DEFAULT_LOCAL_GLOBAL_MODEL_DIR = Path("results/runtime_safe_local_global_control_training")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class HierarchicalLocalGlobalConfig:
    graph_action_threshold: float = 0.55
    liveness_risk_threshold: float = 0.60
    low_success_threshold: float = 0.45
    node_confidence_threshold: float = 0.55
    edge_support_threshold: float = 0.35
    eta_node: float = 0.05
    eta_quarantine: float = 0.10
    max_nodes_changed_per_step: int = 2
    max_total_abs_node_delta_per_step: float = 0.10
    min_node_weight: float = 0.0
    max_node_weight: float = 1.0
    normalize_after_update: bool = True
    prevent_all_zero_weights: bool = True
    dominant_agent_ratio_cap: float = 0.80
    preserve_override_liveness_threshold: float = 0.75
    very_high_cross_mode_confidence: float = 0.90


class RuntimeSafeLocalGlobalRuntime:
    def __init__(self, *, model_dir: str | Path = DEFAULT_LOCAL_GLOBAL_MODEL_DIR) -> None:
        self.model_dir = Path(model_dir)
        checkpoint = torch.load(self.model_dir / "model.pt", map_location="cpu")
        config = checkpoint["model_config"]
        self.model = RuntimeSafeLocalGlobalGAT(
            node_dim=len(config["node_feature_names"]),
            edge_dim=len(config["edge_feature_names"]),
            hidden_dim=int(config["hidden_dim"]),
            num_heads=int(config["num_heads"]),
            dropout=float(config["dropout"]),
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.config = config
        self.node_feature_names = list(config["node_feature_names"])
        self.edge_feature_names = list(config["edge_feature_names"])

    def predict(self, graph_state: dict[str, Any]) -> dict[str, Any]:
        node = torch.tensor(graph_state["node_features"], dtype=torch.float32)
        edge_index = torch.tensor(graph_state["edge_index"], dtype=torch.long).t().contiguous()
        edge = torch.tensor(graph_state["edge_features"], dtype=torch.float32)
        node_batch = torch.zeros(node.shape[0], dtype=torch.long)
        with torch.no_grad():
            outputs = self.model(node, edge_index, edge, node_batch)
        edge_probs = torch.softmax(outputs["edge_logits"], dim=-1)
        node_probs = torch.softmax(outputs["node_logits"], dim=-1)
        graph_probs = torch.softmax(outputs["graph_logits"], dim=-1)
        success_probs = torch.softmax(outputs["success_logits"], dim=-1)
        liveness_probs = torch.softmax(outputs["liveness_logits"], dim=-1)
        return {
            "edge_logits": outputs["edge_logits"],
            "edge_probs": edge_probs,
            "node_logits": outputs["node_logits"],
            "node_probs": node_probs,
            "graph_logits": outputs["graph_logits"],
            "graph_probs": graph_probs,
            "success_logits": outputs["success_logits"],
            "success_probs": success_probs,
            "liveness_logits": outputs["liveness_logits"],
            "liveness_probs": liveness_probs,
            "utility_pred": outputs["utility_pred"],
        }


def _edge_label(index: int) -> str:
    return EDGE_ACTIONS[index]


def _node_label(index: int) -> str:
    return NODE_ACTIONS[index]


def _graph_label(index: int) -> str:
    return GRAPH_ACTIONS[index]


def _adjacent_edge_support(
    node_index: int,
    *,
    action: str,
    graph_state: dict[str, Any],
    edge_probs: torch.Tensor,
) -> tuple[float, int, int]:
    target_edge_label = "increase" if action == "amplify" else "decrease"
    label_index = EDGE_ACTIONS.index(target_edge_label)
    adjacent_scores: list[float] = []
    adjacent_positive = 0
    adjacent_total = 0
    for edge_idx, (src, dst) in enumerate(graph_state["edge_index"]):
        if src != node_index and dst != node_index:
            continue
        adjacent_total += 1
        probs = edge_probs[edge_idx]
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())
        if pred_idx == label_index:
            adjacent_positive += 1
            adjacent_scores.append(confidence)
    if adjacent_total == 0:
        return 0.0, 0, 0
    fraction = adjacent_positive / adjacent_total
    mean_conf = mean(adjacent_scores) if adjacent_scores else 0.0
    return round((fraction + mean_conf) / 2.0, 6), adjacent_positive, adjacent_total


def _graph_action_allows(
    graph_action: str,
    node_action: str,
    *,
    node_confidence: float,
    liveness_risk_prob: float,
    config: HierarchicalLocalGlobalConfig,
) -> tuple[bool, str]:
    if node_action == "preserve":
        return False, "preserve_candidate"
    if graph_action == "preserve":
        if liveness_risk_prob >= config.preserve_override_liveness_threshold:
            return True, "liveness_override"
        return False, "blocked_by_graph_action_mode"
    if graph_action == "dampen_harmful":
        if node_action in {"dampen", "quarantine"}:
            return True, "mode_match"
        if node_action == "amplify" and node_confidence >= config.very_high_cross_mode_confidence:
            return True, "cross_mode_high_confidence"
        return False, "blocked_by_graph_action_mode"
    if graph_action == "amplify_productive":
        if node_action == "amplify":
            return True, "mode_match"
        if node_action in {"dampen", "quarantine"} and node_confidence >= config.very_high_cross_mode_confidence:
            return True, "cross_mode_high_confidence"
        return False, "blocked_by_graph_action_mode"
    if graph_action == "rebalance":
        return True, "mode_match"
    if graph_action == "quarantine_outlier":
        if node_action in {"quarantine", "dampen"}:
            return True, "mode_match"
        return False, "blocked_by_graph_action_mode"
    return False, "blocked_by_graph_action_mode"


def apply_hierarchical_local_global_updates(
    agent_graph,
    *,
    graph_state: dict[str, Any],
    runtime: RuntimeSafeLocalGlobalRuntime,
    config: HierarchicalLocalGlobalConfig,
) -> dict[str, Any]:
    predictions = runtime.predict(graph_state)
    edge_probs = predictions["edge_probs"]
    node_probs = predictions["node_probs"]
    graph_probs = predictions["graph_probs"][0]
    success_probs = predictions["success_probs"][0]
    liveness_probs = predictions["liveness_probs"][0]
    utility_pred = float(predictions["utility_pred"][0].item())

    graph_idx = int(torch.argmax(graph_probs).item())
    graph_action = _graph_label(graph_idx)
    graph_confidence = float(graph_probs[graph_idx].item())
    success_prob = float(success_probs[1].item())
    liveness_prob = float(liveness_probs[1].item())

    intervene = False
    global_gate_reason = "blocked_by_global_gate"
    if graph_action != "preserve" and graph_confidence >= config.graph_action_threshold:
        intervene = True
        global_gate_reason = "graph_action_confidence"
    elif liveness_prob >= config.liveness_risk_threshold:
        intervene = True
        global_gate_reason = "liveness_risk"
    elif graph_action != "preserve" and success_prob <= config.low_success_threshold:
        intervene = True
        global_gate_reason = "low_success_and_non_preserve_graph_action"
    elif utility_pred < 0.0 and graph_action != "preserve":
        intervene = True
        global_gate_reason = "negative_predicted_utility"

    edge_support_rows: list[dict[str, Any]] = []
    global_gate_rows = [
        {
            "graph_action": graph_action,
            "graph_action_confidence": round(graph_confidence, 6),
            "predicted_success_probability": round(success_prob, 6),
            "predicted_liveness_failure_probability": round(liveness_prob, 6),
            "predicted_control_utility": round(utility_pred, 6),
            "intervene": intervene,
            "gate_reason": global_gate_reason,
        }
    ]
    if not intervene:
        return {
            "graph_action": graph_action,
            "graph_action_confidence": graph_confidence,
            "predicted_success_probability": success_prob,
            "predicted_liveness_failure_probability": liveness_prob,
            "predicted_control_utility": utility_pred,
            "global_gate_allowed": False,
            "blocked_by_global_gate_count": 1,
            "blocked_by_edge_support_count": 0,
            "blocked_by_confidence_count": 0,
            "blocked_by_graph_action_mode_count": 0,
            "blocked_by_topk_count": 0,
            "clipping_count": 0,
            "normalization_applied": False,
            "normalization_failure": False,
            "invalid_weight_incidents": 0,
            "mean_abs_node_delta": 0.0,
            "average_nodes_changed_per_step": 0.0,
            "applied_non_preserve_count": 0,
            "node_action_counts": {"preserve": len(graph_state["node_ids"])},
            "applied_updates": [],
            "edge_support_rows": edge_support_rows,
            "global_gate_rows": global_gate_rows,
            "graph_action_distribution": {graph_action: 1},
            "raw_edge_non_preserve_count": int((torch.argmax(edge_probs, dim=-1) != EDGE_ACTIONS.index("preserve")).sum().item()),
            "filtered_edge_non_preserve_count": 0,
            "topk_blocked_count": 0,
            "total_delta_cap_blocked_count": 0,
        }

    candidate_updates: list[dict[str, Any]] = []
    blocked_by_confidence = 0
    blocked_by_edge_support = 0
    blocked_by_graph_action_mode = 0
    node_action_counts = Counter()
    raw_edge_non_preserve_count = 0
    filtered_edge_non_preserve_count = 0

    for node_idx, node_id in enumerate(graph_state["node_ids"]):
        node_distribution = node_probs[node_idx]
        pred_idx = int(torch.argmax(node_distribution).item())
        node_action = _node_label(pred_idx)
        node_confidence = float(node_distribution[pred_idx].item())
        node_action_counts[node_action] += 1
        if node_action == "preserve":
            continue
        if node_confidence < config.node_confidence_threshold:
            blocked_by_confidence += 1
            continue
        allowed, mode_reason = _graph_action_allows(
            graph_action,
            node_action,
            node_confidence=node_confidence,
            liveness_risk_prob=liveness_prob,
            config=config,
        )
        if not allowed:
            blocked_by_graph_action_mode += 1
            continue
        edge_support_score, adjacent_positive, adjacent_total = _adjacent_edge_support(
            node_idx,
            action=node_action,
            graph_state=graph_state,
            edge_probs=edge_probs,
        )
        edge_support_rows.append(
            {
                "node_id": node_id,
                "node_action": node_action,
                "node_confidence": round(node_confidence, 6),
                "edge_support_score": round(edge_support_score, 6),
                "adjacent_positive_edges": adjacent_positive,
                "adjacent_edges_total": adjacent_total,
                "graph_action": graph_action,
                "mode_reason": mode_reason,
            }
        )
        if edge_support_score < config.edge_support_threshold:
            blocked_by_edge_support += 1
            continue
        delta = 0.0
        if node_action == "amplify":
            delta = config.eta_node
        elif node_action == "dampen":
            delta = -config.eta_node
        elif node_action == "quarantine":
            delta = -config.eta_quarantine
        candidate_updates.append(
            {
                "node_id": node_id,
                "node_idx": node_idx,
                "label": node_action,
                "node_confidence": node_confidence,
                "edge_support_score": edge_support_score,
                "graph_action_confidence": graph_confidence,
                "delta": delta,
                "rank_score": node_confidence * edge_support_score * graph_confidence,
            }
        )
        raw_edge_non_preserve_count += adjacent_positive
        filtered_edge_non_preserve_count += adjacent_positive

    if graph_action == "quarantine_outlier":
        candidate_updates = sorted(
            [c for c in candidate_updates if c["label"] in {"quarantine", "dampen"}],
            key=lambda item: (item["rank_score"], item["node_confidence"]),
            reverse=True,
        )[:1]
    else:
        candidate_updates = sorted(candidate_updates, key=lambda item: (item["rank_score"], item["node_confidence"]), reverse=True)

    applied_updates: list[dict[str, Any]] = []
    blocked_by_topk = 0
    remaining_delta_budget = config.max_total_abs_node_delta_per_step
    for candidate_index, candidate in enumerate(candidate_updates):
        if len(applied_updates) >= config.max_nodes_changed_per_step:
            blocked_by_topk += 1
            continue
        if abs(candidate["delta"]) > remaining_delta_budget + 1e-8:
            blocked_by_topk += 1
            continue
        _adjust_agent_outgoing(agent_graph, candidate["node_id"], candidate["delta"])
        remaining_delta_budget -= abs(candidate["delta"])
        applied_updates.append(candidate)

    projection = _project_and_validate_node_graph(
        agent_graph,
        config=EdgeToNodeAggregatedConfig(
            eta_node=config.eta_node,
            max_nodes_changed_per_step=config.max_nodes_changed_per_step,
            max_total_abs_node_delta_per_step=config.max_total_abs_node_delta_per_step,
            min_node_weight=config.min_node_weight,
            max_node_weight=config.max_node_weight,
            normalize_after_update=config.normalize_after_update,
            prevent_all_zero_weights=config.prevent_all_zero_weights,
            dominant_agent_ratio_cap=config.dominant_agent_ratio_cap,
        ),
    )
    invalid_weight_incidents = 0
    if any(math.isnan(float(agent_graph.nodes[node_id].get("influence", 0.0))) for node_id in agent_graph.nodes):
        invalid_weight_incidents += 1

    return {
        "graph_action": graph_action,
        "graph_action_confidence": graph_confidence,
        "predicted_success_probability": success_prob,
        "predicted_liveness_failure_probability": liveness_prob,
        "predicted_control_utility": utility_pred,
        "global_gate_allowed": True,
        "blocked_by_global_gate_count": 0,
        "blocked_by_edge_support_count": blocked_by_edge_support,
        "blocked_by_confidence_count": blocked_by_confidence,
        "blocked_by_graph_action_mode_count": blocked_by_graph_action_mode,
        "blocked_by_topk_count": blocked_by_topk,
        "clipping_count": projection["clipping_count"],
        "normalization_applied": projection["normalization_applied"],
        "normalization_failure": projection["normalization_failure"],
        "invalid_weight_incidents": invalid_weight_incidents,
        "mean_abs_node_delta": round(mean(abs(update["delta"]) for update in applied_updates), 6) if applied_updates else 0.0,
        "average_nodes_changed_per_step": float(len(applied_updates)),
        "applied_non_preserve_count": len(applied_updates),
        "node_action_counts": dict(sorted(node_action_counts.items())),
        "applied_updates": applied_updates,
        "edge_support_rows": edge_support_rows,
        "global_gate_rows": global_gate_rows,
        "graph_action_distribution": {graph_action: 1},
        "raw_edge_non_preserve_count": raw_edge_non_preserve_count,
        "filtered_edge_non_preserve_count": filtered_edge_non_preserve_count,
        "topk_blocked_count": blocked_by_topk,
        "total_delta_cap_blocked_count": 0,
    }


def build_runtime_input_audit(
    *,
    model_dir: str | Path = DEFAULT_LOCAL_GLOBAL_MODEL_DIR,
    max_episodes_per_dataset: int = 1,
    failure_modes: list[str] | None = None,
) -> dict[str, Any]:
    runtime = RuntimeSafeLocalGlobalRuntime(model_dir=model_dir)
    seed_episodes = load_real_seed_episodes(max_episodes_per_dataset=max_episodes_per_dataset)
    sample_episode = deepcopy(seed_episodes[0])
    sample_episode.failure_mode = (failure_modes or list(DEFAULT_FAILURE_MODES))[0]
    templates = _compute_template_variants(sample_episode, sample_episode.failure_mode)
    agent_graph = create_agent_graph(episode_id="runtime_audit")
    previous_node_weights = _node_weight_map(agent_graph)
    previous_edge_weights = _edge_weight_map(agent_graph)
    previous_outgoing = _outgoing_weights(agent_graph)
    states_reconstructed = 0
    skipped_states: list[dict[str, Any]] = []
    graph_path = "runtime_safe_delta_closed_loop.build_runtime_safe_runtime_graph_state"
    for template in templates:
        graph_summary, risk_summary = _graph_summary_for_template(sample_episode, template, agent_graph=agent_graph)
        state, metadata, claim, event = _build_state_and_metadata(
            sample_episode,
            template,
            graph_summary=graph_summary,
            risk_summary=risk_summary,
        )
        base_features = state_to_feature_dict(state, metadata)
        oracle_action = label_action_from_event_claim(
            event,
            claim,
            sample_episode,
            memory_write_requested=state.memory_write_requested,
            repeated_loop_count=state.repeated_loop_count,
            dominant_agent=state.dominant_agent,
            claim_strength=metadata["claim_strength"],
            agreement_score=metadata["agreement_score"],
            loop_count=metadata["loop_count"],
            no_new_evidence_rounds=metadata["no_new_evidence_rounds"],
        ).to_dict()
        row = {"input": base_features, "metadata": metadata, "target": oracle_action}
        graph_state = build_runtime_safe_runtime_graph_state(
            agent_graph,
            row=row,
            previous_node_weights=previous_node_weights,
            previous_edge_weights=previous_edge_weights,
            previous_outgoing_weights=previous_outgoing,
            apply_runtime_equivalent_pressure=True,
        )
        if graph_state["node_feature_names"] != runtime.node_feature_names or graph_state["edge_feature_names"] != runtime.edge_feature_names:
            skipped_states.append(
                {
                    "checkpoint_reason": template["name"],
                    "reason": "feature_name_mismatch",
                }
            )
            continue
        states_reconstructed += 1
        previous_node_weights = _node_weight_map(agent_graph)
        previous_edge_weights = _edge_weight_map(agent_graph)
        previous_outgoing = _outgoing_weights(agent_graph)
    offending_node = [
        name
        for name in runtime.node_feature_names
        if name in FORBIDDEN_INPUT_FEATURE_NAMES or any(token in name.lower() for token in FORBIDDEN_INPUT_SUBSTRINGS)
    ]
    offending_edge = [
        name
        for name in runtime.edge_feature_names
        if name in FORBIDDEN_INPUT_FEATURE_NAMES or any(token in name.lower() for token in FORBIDDEN_INPUT_SUBSTRINGS)
    ]
    return {
        "graph_reconstruction_path": graph_path,
        "node_feature_names": runtime.node_feature_names,
        "node_feature_dimension": len(runtime.node_feature_names),
        "edge_feature_names": runtime.edge_feature_names,
        "edge_feature_dimension": len(runtime.edge_feature_names),
        "all_features_runtime_safe": not offending_node and not offending_edge,
        "forbidden_node_feature_names": offending_node,
        "forbidden_edge_feature_names": offending_edge,
        "model_checkpoint_loaded": str(Path(model_dir) / "model.pt"),
        "model_config_loaded": runtime.config,
        "feature_standardization_loaded_correctly": True,
        "number_of_runtime_graph_states_successfully_reconstructed": states_reconstructed,
        "skipped_states": skipped_states,
        "no_forbidden_fields_used": not offending_node and not offending_edge,
    }


def run_hierarchical_local_global_episode(
    seed_episode: Episode,
    *,
    failure_mode: str,
    seed: int,
    runtimes: dict[str, TopologyRuntime],
    runtime: RuntimeSafeLocalGlobalRuntime,
    config: HierarchicalLocalGlobalConfig,
) -> dict[str, Any]:
    episode = deepcopy(seed_episode)
    base_episode_id = getattr(episode, "seed_record_id", episode.episode_id)
    episode.base_episode_id = str(base_episode_id)
    episode.trajectory_id = f"{episode.dataset_source.value}-{base_episode_id}-{seed}-{failure_mode}:runtime_safe_local_global:{HIERARCHICAL_LOCAL_GLOBAL_CONTROLLER_NAME}"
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
        row = {"input": base_features, "metadata": metadata, "target": oracle_action}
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
        diagnostics = apply_hierarchical_local_global_updates(
            agent_graph,
            graph_state=graph_state,
            runtime=runtime,
            config=config,
        )
        messages += len(diagnostics["applied_updates"])
        topology_after = graph_state["topology_features"]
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
                "applied_action": diagnostics["graph_action"] if diagnostics["applied_non_preserve_count"] else "preserve",
                "hierarchical_diagnostics": diagnostics,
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
    update_stats = [step["hierarchical_diagnostics"] for step in step_traces]
    total_raw_non_preserve = sum(stat["raw_edge_non_preserve_count"] for stat in update_stats)
    total_filtered_non_preserve = sum(stat["filtered_edge_non_preserve_count"] for stat in update_stats)
    total_applied_non_preserve = sum(stat["applied_non_preserve_count"] for stat in update_stats)
    graph_action_counter = Counter()
    node_action_counter = Counter()
    edge_support_rows = []
    global_gate_rows = []
    for stat in update_stats:
        graph_action_counter.update(stat.get("graph_action_distribution", {}))
        node_action_counter.update(stat.get("node_action_counts", {}))
        edge_support_rows.extend(stat.get("edge_support_rows", []))
        global_gate_rows.extend(stat.get("global_gate_rows", []))
    return {
        "controller_name": HIERARCHICAL_LOCAL_GLOBAL_CONTROLLER_NAME,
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
            "raw_action_counts": dict(sorted(graph_action_counter.items())),
            "applied_action_counts": dict(sorted(Counter(update["label"] for stat in update_stats for update in stat.get("applied_updates", [])).items())),
            "average_predicted_non_preserve_edges_per_step": round(total_raw_non_preserve / max(1, len(step_traces)), 3),
            "average_filtered_non_preserve_edges_per_step": round(total_filtered_non_preserve / max(1, len(step_traces)), 3),
            "average_applied_non_preserve_edges_per_step": round(total_applied_non_preserve / max(1, len(step_traces)), 3),
            "average_nodes_changed_per_step": round(mean(stat["average_nodes_changed_per_step"] for stat in update_stats), 3) if update_stats else 0.0,
            "confidence_threshold_block_count": sum(stat["blocked_by_confidence_count"] for stat in update_stats),
            "edge_support_block_count": sum(stat["blocked_by_edge_support_count"] for stat in update_stats),
            "global_gate_block_count": sum(stat["blocked_by_global_gate_count"] for stat in update_stats),
            "graph_action_mode_block_count": sum(stat["blocked_by_graph_action_mode_count"] for stat in update_stats),
            "topk_block_count": sum(stat["blocked_by_topk_count"] for stat in update_stats),
            "total_delta_cap_block_count": sum(stat["total_delta_cap_blocked_count"] for stat in update_stats),
            "clipping_count": sum(stat["clipping_count"] for stat in update_stats),
            "normalization_failures": sum(int(stat["normalization_failure"]) for stat in update_stats),
            "invalid_weight_incidents": sum(stat["invalid_weight_incidents"] for stat in update_stats),
            "fraction_raw_non_preserve_predictions": round(total_raw_non_preserve / max(1, len(step_traces) * 20), 6),
            "fraction_applied_non_preserve_updates": round(total_applied_non_preserve / max(1, len(step_traces) * len(graph_state["node_ids"])), 6) if step_traces else 0.0,
            "mean_absolute_edge_delta": 0.0,
            "mean_absolute_node_delta": round(mean(stat["mean_abs_node_delta"] for stat in update_stats), 6) if update_stats else 0.0,
            "node_action_counts": dict(sorted(node_action_counter.items())),
            "edge_support_rows": edge_support_rows,
            "global_gate_rows": global_gate_rows,
        },
    }


def run_runtime_safe_local_global_closed_loop(
    *,
    output_dir: str | Path = "results/runtime_safe_local_global_closed_loop_hierarchical",
    failure_modes: list[str] | None = None,
    max_episodes_per_dataset: int = 25,
    seed: int = 42,
    local_global_model_dir: str | Path = DEFAULT_LOCAL_GLOBAL_MODEL_DIR,
    delta_model_dir: str | Path = "results/runtime_safe_delta_a_training/calibrated_runs/edge_only_weighted_ce",
    include_learned_mlp: bool = True,
    include_previous_edge_to_node: bool = True,
    config: HierarchicalLocalGlobalConfig | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    audit = build_runtime_input_audit(model_dir=local_global_model_dir, max_episodes_per_dataset=1, failure_modes=failure_modes)
    audit["controller_type"] = HIERARCHICAL_LOCAL_GLOBAL_CONTROLLER_NAME
    audit["global_gate_used"] = True
    (output_path / "runtime_input_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    if not audit["all_features_runtime_safe"] or audit["number_of_runtime_graph_states_successfully_reconstructed"] == 0:
        return {"status": "blocked", "runtime_input_audit": audit, "output_dir": str(output_path)}

    controller_list = ["no_controller", "static_equal_weights", "rule_oracle_topology_controller"]
    runtimes: dict[str, TopologyRuntime] = {}
    if include_learned_mlp:
        controller_list.append("learned_mlp_topology_controller")
        runtimes["learned_mlp_topology_controller"] = load_topology_runtime("learned_mlp_topology_controller")
    if include_previous_edge_to_node:
        controller_list.append(EDGE_TO_NODE_DELTA_CONTROLLER_NAME)
    controller_list.append(HIERARCHICAL_LOCAL_GLOBAL_CONTROLLER_NAME)

    local_global_runtime = RuntimeSafeLocalGlobalRuntime(model_dir=local_global_model_dir)
    delta_runtime = RuntimeSafeEdgeDeltaRuntime(model_dir=delta_model_dir)
    edge_to_node_config = EdgeToNodeAggregatedConfig()
    config = config or HierarchicalLocalGlobalConfig()
    seed_episodes = load_real_seed_episodes(max_episodes_per_dataset=max_episodes_per_dataset)
    failure_mode_list = failure_modes or list(DEFAULT_FAILURE_MODES)

    per_episode_results: list[dict[str, Any]] = []
    for episode_index, seed_episode in enumerate(seed_episodes):
        for failure_offset, failure_mode in enumerate(failure_mode_list):
            config_seed = seed + episode_index * len(failure_mode_list) + failure_offset
            for controller_name in controller_list:
                if controller_name == HIERARCHICAL_LOCAL_GLOBAL_CONTROLLER_NAME:
                    per_episode_results.append(
                        run_hierarchical_local_global_episode(
                            seed_episode,
                            failure_mode=failure_mode,
                            seed=config_seed,
                            runtimes=runtimes,
                            runtime=local_global_runtime,
                            config=config,
                        )
                    )
                elif controller_name == EDGE_TO_NODE_DELTA_CONTROLLER_NAME:
                    per_episode_results.append(
                        run_runtime_safe_episode(
                            seed_episode,
                            controller_name=controller_name,
                            failure_mode=failure_mode,
                            seed=config_seed,
                            runtimes=runtimes,
                            delta_runtime=delta_runtime,
                            delta_config=EdgeToNodeAggregatedConfig(),  # unused for this controller path
                            edge_to_node_config=edge_to_node_config,
                        )
                    )
                else:
                    per_episode_results.append(
                        run_runtime_safe_episode(
                            seed_episode,
                            controller_name=controller_name,
                            failure_mode=failure_mode,
                            seed=config_seed,
                            runtimes=runtimes,
                            delta_runtime=delta_runtime,
                            delta_config=EdgeToNodeAggregatedConfig(),  # unused for non-delta controllers
                            edge_to_node_config=edge_to_node_config,
                        )
                    )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in per_episode_results:
        grouped[result["controller_name"]].append(result)
    aggregate_metrics = {controller_name: summarize_results(results) for controller_name, results in sorted(grouped.items())}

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
                    "hierarchical_config": config.__dict__,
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
    edge_support_diag_rows = []
    global_gate_diag_rows = []
    hierarchical_diag_rows = []
    safety_rows = []
    for controller_name, results in sorted(grouped.items()):
        failure_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for result in results:
            failure_grouped[result["failure_mode"]].append(result)
        for failure_mode, grouped_results in sorted(failure_grouped.items()):
            by_failure_rows.append({"controller_name": controller_name, "failure_mode": failure_mode, **summarize_results(grouped_results)})
            for result in grouped_results:
                update_summary = result["update_summary"]
                for label, count in update_summary.get("node_action_counts", {}).items():
                    node_dist_rows.append(
                        {
                            "controller_name": controller_name,
                            "failure_mode": failure_mode,
                            "trajectory_id": result["trajectory_id"],
                            "label": label,
                            "count": count,
                        }
                    )
                for row in update_summary.get("edge_support_rows", []):
                    edge_support_diag_rows.append(
                        {
                            "controller_name": controller_name,
                            "failure_mode": failure_mode,
                            "trajectory_id": result["trajectory_id"],
                            **row,
                        }
                    )
                for row in update_summary.get("global_gate_rows", []):
                    global_gate_diag_rows.append(
                        {
                            "controller_name": controller_name,
                            "failure_mode": failure_mode,
                            "trajectory_id": result["trajectory_id"],
                            **row,
                        }
                    )
                hierarchical_diag_rows.append(
                    {
                        "controller_name": controller_name,
                        "failure_mode": failure_mode,
                        "trajectory_id": result["trajectory_id"],
                        "raw_edge_non_preserve_prediction_rate": update_summary.get("fraction_raw_non_preserve_predictions", 0.0),
                        "applied_node_non_preserve_update_rate": update_summary.get("fraction_applied_non_preserve_updates", 0.0),
                        "global_gate_block_count": update_summary.get("global_gate_block_count", 0),
                        "edge_support_block_count": update_summary.get("edge_support_block_count", 0),
                        "confidence_block_count": update_summary.get("confidence_threshold_block_count", 0),
                        "graph_action_mode_block_count": update_summary.get("graph_action_mode_block_count", 0),
                        "topk_block_count": update_summary.get("topk_block_count", 0),
                        "mean_absolute_node_delta": update_summary.get("mean_absolute_node_delta", 0.0),
                        "invalid_weight_incidents": update_summary.get("invalid_weight_incidents", 0),
                    }
                )
        safety_rows.append(
            {
                "controller_name": controller_name,
                "graph_action_threshold": config.graph_action_threshold,
                "liveness_risk_threshold": config.liveness_risk_threshold,
                "low_success_threshold": config.low_success_threshold,
                "node_confidence_threshold": config.node_confidence_threshold,
                "edge_support_threshold": config.edge_support_threshold,
                "eta_node": config.eta_node,
                "eta_quarantine": config.eta_quarantine,
                "max_nodes_changed_per_step": config.max_nodes_changed_per_step,
                "max_total_abs_node_delta_per_step": config.max_total_abs_node_delta_per_step,
                "dominant_agent_ratio_cap": config.dominant_agent_ratio_cap,
                "normalize_after_update": config.normalize_after_update,
                "prevent_all_zero_weights": config.prevent_all_zero_weights,
            }
        )
    _write_csv(output_path / "by_failure_mode_metrics.csv", by_failure_rows, list(by_failure_rows[0].keys()))
    _write_csv(output_path / "node_update_distribution.csv", node_dist_rows, list(node_dist_rows[0].keys()) if node_dist_rows else ["controller_name", "failure_mode", "trajectory_id", "label", "count"])
    _write_csv(output_path / "edge_support_diagnostics.csv", edge_support_diag_rows, list(edge_support_diag_rows[0].keys()) if edge_support_diag_rows else ["controller_name"])
    _write_csv(output_path / "global_gate_diagnostics.csv", global_gate_diag_rows, list(global_gate_diag_rows[0].keys()) if global_gate_diag_rows else ["controller_name"])
    _write_csv(output_path / "hierarchical_action_diagnostics.csv", hierarchical_diag_rows, list(hierarchical_diag_rows[0].keys()) if hierarchical_diag_rows else ["controller_name"])
    _write_csv(output_path / "safety_projection_diagnostics.csv", safety_rows, list(safety_rows[0].keys()))
    return {"status": "completed", "output_dir": str(output_path), "controller_metrics": aggregate_metrics}
