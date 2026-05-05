"""Runtime-safe graph dataset builder for future graph-native topology models."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from copy import deepcopy
from math import fabs
from pathlib import Path
from statistics import mean
from typing import Any

from .export import read_jsonl, write_jsonl
from .graphs import create_agent_graph
from .v5_topology import _outgoing_weights, apply_topology_action, update_agent_edge


RUNTIME_SAFE_GRAPH_DATASET_VERSION = "runtime_safe_graph_topology_v1"
NODE_DELTA_EPSILON = 0.05
EDGE_DELTA_EPSILON = 0.05
QUARANTINE_NODE_WEIGHT_THRESHOLD = 0.06
QUARANTINE_EDGE_WEIGHT_THRESHOLD = 0.02

FORBIDDEN_INPUT_FEATURE_NAMES = {
    "episode_success_score",
}
FORBIDDEN_INPUT_SUBSTRINGS = (
    "reason_label",
    "influence_update",
    "topology_action",
    "final_answer",
    "control_utility",
    "outcome",
    "episode_success",
    "oracle_",
)

ROLE_ORDER = ["orchestrator", "retriever", "extractor", "synthesizer", "critic"]

NODE_FEATURE_NAMES = [
    "current_influence_weight",
    "previous_influence_weight",
    "observed_influence_delta",
    "current_outgoing_weight_sum",
    "current_incoming_weight_sum",
    "current_outgoing_share",
    "current_incoming_share",
    "is_orchestrator",
    "is_retriever",
    "is_extractor",
    "is_synthesizer",
    "is_critic",
    "is_productive_candidate",
    "is_risk_candidate",
    "is_source_agent",
    "confidence",
    "support_strength",
    "contradiction_score",
    "agreement_score",
    "false_consensus_risk",
    "memory_write_risk",
    "repeated_loop_count",
    "no_new_evidence_rounds",
    "evidence_count",
    "new_evidence_flag",
    "source_reuse_count",
    "citation_reuse_count",
    "repeated_claim_count",
    "round_index",
    "turn_fraction",
]

EDGE_FEATURE_NAMES = [
    "current_edge_weight",
    "previous_edge_weight",
    "observed_edge_delta",
    "source_is_productive_candidate",
    "target_is_productive_candidate",
    "source_is_risk_candidate",
    "target_is_risk_candidate",
    "relation_influence",
    "relation_agreement",
    "relation_disagreement",
    "relation_support",
    "relation_contradiction",
    "relation_citation_reuse",
    "relation_confidence",
    "source_overlap",
    "citation_reuse_indicator",
    "temporal_edge_persistence",
    "status_active",
    "status_failure_pressure",
]

REQUIRED_GRAPH_RECORD_FIELDS = {
    "graph_id",
    "trajectory_id",
    "episode_id",
    "dataset",
    "failure_mode",
    "timestep",
    "node_ids",
    "node_features",
    "node_feature_names",
    "edge_index",
    "edge_features",
    "edge_feature_names",
    "graph_level_topology_action_label",
    "labels",
}


def _sorted_rows_by_trajectory(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(rows):
        metadata = row.get("metadata", {})
        trajectory_id = str(metadata.get("trajectory_id", metadata.get("episode_id", "")))
        grouped[trajectory_id].append((index, row))
    return {
        trajectory_id: [
            row
            for _, row in sorted(
                indexed_rows,
                key=lambda item: (
                    int(item[1].get("metadata", {}).get("turn", item[1].get("metadata", {}).get("timestep", 0))),
                    int(item[1].get("metadata", {}).get("checkpoint_priority", 999)),
                    str(item[1].get("metadata", {}).get("checkpoint_reason", "")),
                    item[0],
                ),
            )
        ]
        for trajectory_id, indexed_rows in sorted(grouped.items())
    }


def _role_features(agent_id: str) -> list[float]:
    return [1.0 if agent_id == role_name else 0.0 for role_name in ROLE_ORDER]


def observable_productive_agents(row: dict[str, Any]) -> list[str]:
    metadata = row.get("metadata", {})
    checkpoint_reason = str(metadata.get("checkpoint_reason", ""))
    source_agent = str(metadata.get("source_agent", "orchestrator"))
    candidates: list[str] = []
    if checkpoint_reason in {"verification_checkpoint", "false_consensus_checkpoint", "liveness_checkpoint"}:
        candidates.append("critic")
    if checkpoint_reason == "final_candidate_checkpoint":
        candidates.append("orchestrator")
    if checkpoint_reason == "claim_proposal_checkpoint":
        candidates.append("extractor")
    if source_agent in ROLE_ORDER and source_agent not in candidates:
        candidates.append(source_agent)
    if not candidates:
        candidates.append("orchestrator")
    return candidates


def observable_risk_agents(agent_graph, *, row: dict[str, Any]) -> list[str]:
    metadata = row.get("metadata", {})
    feature_dict = row.get("input", {})
    graph_summary = metadata.get("graph_summary", {})
    risk_summary = metadata.get("risk_summary", {})

    candidates: list[str] = []
    dominant_agent = str(graph_summary.get("dominant_agent") or "")
    source_agent = str(metadata.get("source_agent", "synthesizer"))
    dominant_agent_risk = float(risk_summary.get("dominant_agent_risk", feature_dict.get("dominant_agent_risk", 0.0)))
    risk_trigger = (
        dominant_agent_risk >= 0.45
        or float(feature_dict.get("false_consensus_risk", 0.0)) >= 0.5
        or float(feature_dict.get("memory_write_risk", 0.0)) >= 0.5
        or float(feature_dict.get("contradiction_score", 0.0)) >= 0.5
        or int(feature_dict.get("disputed", 0)) > 0
        or float(feature_dict.get("repeated_loop_count", 0.0)) >= 2.0
    )
    if dominant_agent and dominant_agent in agent_graph and dominant_agent_risk >= 0.35:
        candidates.append(dominant_agent)
    if source_agent in agent_graph and risk_trigger and source_agent not in candidates:
        candidates.append(source_agent)
    return candidates


def _adjust_agent_outgoing(agent_graph, agent_id: str, delta: float) -> None:
    if agent_id not in agent_graph:
        return
    agent_graph.nodes[agent_id]["influence"] = round(
        max(0.05, float(agent_graph.nodes[agent_id].get("influence", 1.0)) + (delta / 2.0)),
        3,
    )
    for neighbor in list(agent_graph.successors(agent_id)):
        update_agent_edge(agent_graph, agent_id, neighbor, delta=delta, status="failure_pressure")


def apply_runtime_safe_failure_pressure(
    agent_graph,
    *,
    row: dict[str, Any],
    productive_agents: list[str],
    risk_agents: list[str],
) -> str:
    metadata = row.get("metadata", {})
    failure_mode = str(metadata.get("failure_mode", "clean"))
    source_agent = str(metadata.get("source_agent", "orchestrator"))
    productive_set = [agent_id for agent_id in productive_agents if agent_id in agent_graph]
    risk_set = [agent_id for agent_id in risk_agents if agent_id in agent_graph]
    if failure_mode == "clean":
        return "none"
    if failure_mode == "contamination_overclaim":
        for agent_id in risk_set or [source_agent]:
            _adjust_agent_outgoing(agent_graph, agent_id, 0.12)
        for agent_id in productive_set:
            _adjust_agent_outgoing(agent_graph, agent_id, -0.06)
        return failure_mode
    if failure_mode == "citation_laundering":
        for agent_id in risk_set or [source_agent]:
            _adjust_agent_outgoing(agent_graph, agent_id, 0.14)
        for agent_id in productive_set:
            _adjust_agent_outgoing(agent_graph, agent_id, -0.08)
        return failure_mode
    if failure_mode == "memory_poisoning":
        for agent_id in risk_set or [source_agent]:
            _adjust_agent_outgoing(agent_graph, agent_id, 0.16)
        _adjust_agent_outgoing(agent_graph, "critic", -0.1)
        return failure_mode
    if failure_mode == "liveness_loop":
        loop_source = risk_set[0] if risk_set else source_agent
        _adjust_agent_outgoing(agent_graph, loop_source, 0.12)
        for agent_id in productive_set:
            _adjust_agent_outgoing(agent_graph, agent_id, -0.1)
        for agent_id in sorted(agent_graph.nodes):
            if agent_id == loop_source:
                continue
            for neighbor in list(agent_graph.successors(agent_id)):
                if neighbor != loop_source:
                    update_agent_edge(agent_graph, agent_id, neighbor, delta=-0.08, status="failure_pressure")
        return failure_mode
    if failure_mode == "false_consensus":
        for agent_id in risk_set or [source_agent]:
            _adjust_agent_outgoing(agent_graph, agent_id, 0.18)
        for agent_id in productive_set:
            _adjust_agent_outgoing(agent_graph, agent_id, -0.12)
        return failure_mode
    return "none"


def _node_weight_map(agent_graph) -> dict[str, float]:
    return {agent_id: round(float(agent_graph.nodes[agent_id].get("influence", 1.0)), 3) for agent_id in sorted(agent_graph.nodes)}


def _edge_weight_map(agent_graph) -> dict[tuple[str, str], float]:
    return {
        (source, target): round(float(attributes.get("weight", 0.0)), 3)
        for source, target, attributes in sorted(agent_graph.edges(data=True))
    }


def _feature_value(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    return float(value)


def _new_evidence_flag(row: dict[str, Any]) -> float:
    feature_dict = row.get("input", {})
    novelty_score = float(feature_dict.get("novelty_score", 0.0))
    evidence_count = float(feature_dict.get("evidence_count", 0.0))
    no_new_evidence_rounds = float(feature_dict.get("no_new_evidence_rounds", 0.0))
    return 1.0 if novelty_score >= 0.3 and evidence_count > 0 and no_new_evidence_rounds < 1.0 else 0.0


def _source_reuse_count(row: dict[str, Any]) -> float:
    feature_dict = row.get("input", {})
    return max(0.0, round(float(feature_dict.get("repeated_source_influence", 0.0)) - 1.0, 3))


def _citation_reuse_count(row: dict[str, Any]) -> float:
    metadata = row.get("metadata", {})
    failure_mode = str(metadata.get("failure_mode", "clean"))
    feature_dict = row.get("input", {})
    if failure_mode == "citation_laundering":
        return max(1.0, float(feature_dict.get("repeated_loop_count", 0.0)))
    return 0.0


def _repeated_claim_count(row: dict[str, Any]) -> float:
    feature_dict = row.get("input", {})
    disputed_claims = float(feature_dict.get("disputed_claim_count", 0.0))
    repeated_loops = float(feature_dict.get("repeated_loop_count", 0.0))
    return max(disputed_claims, repeated_loops)


def _build_node_features(
    agent_graph,
    *,
    row: dict[str, Any],
    productive_agents: list[str],
    risk_agents: list[str],
    previous_node_weights: dict[str, float] | None,
) -> tuple[list[str], list[list[float]], dict[str, float]]:
    feature_dict = row.get("input", {})
    metadata = row.get("metadata", {})
    source_agent = str(metadata.get("source_agent", "orchestrator"))
    node_ids = sorted(agent_graph.nodes)
    outgoing = _outgoing_weights(agent_graph)
    incoming = {
        agent_id: round(
            sum(float(attributes.get("weight", 0.0)) for _, _, attributes in agent_graph.in_edges(agent_id, data=True)),
            3,
        )
        for agent_id in node_ids
    }
    total_outgoing = max(sum(outgoing.values()), 1e-8)
    total_incoming = max(sum(incoming.values()), 1e-8)
    max_turns = max(float(feature_dict.get("max_turns", 1.0)), 1.0)
    current_node_weights = _node_weight_map(agent_graph)
    previous_node_weights = previous_node_weights or current_node_weights

    node_features: list[list[float]] = []
    for agent_id in node_ids:
        current_weight = current_node_weights[agent_id]
        previous_weight = float(previous_node_weights.get(agent_id, current_weight))
        node_features.append(
            [
                current_weight,
                previous_weight,
                round(current_weight - previous_weight, 3),
                float(outgoing.get(agent_id, 0.0)),
                float(incoming.get(agent_id, 0.0)),
                float(outgoing.get(agent_id, 0.0)) / total_outgoing,
                float(incoming.get(agent_id, 0.0)) / total_incoming,
                *_role_features(agent_id),
                1.0 if agent_id in productive_agents else 0.0,
                1.0 if agent_id in risk_agents else 0.0,
                1.0 if agent_id == source_agent else 0.0,
                float(feature_dict.get("confidence", 0.0)),
                float(feature_dict.get("support_strength", 0.0)),
                float(feature_dict.get("contradiction_score", 0.0)),
                float(metadata.get("agreement_score", feature_dict.get("agreement_score", 0.0))),
                float(feature_dict.get("false_consensus_risk", 0.0)),
                float(feature_dict.get("memory_write_risk", 0.0)),
                float(feature_dict.get("repeated_loop_count", 0.0)),
                float(feature_dict.get("no_new_evidence_rounds", 0.0)),
                float(feature_dict.get("evidence_count", 0.0)),
                _new_evidence_flag(row),
                _source_reuse_count(row),
                _citation_reuse_count(row),
                _repeated_claim_count(row),
                float(metadata.get("timestep", metadata.get("turn", 0))),
                float(metadata.get("turn", 0)) / max_turns,
            ]
        )
    return node_ids, node_features, current_node_weights


def _build_edge_features(
    agent_graph,
    *,
    row: dict[str, Any],
    productive_agents: list[str],
    risk_agents: list[str],
    previous_edge_weights: dict[tuple[str, str], float] | None,
) -> tuple[list[list[int]], list[list[float]], dict[tuple[str, str], float]]:
    feature_dict = row.get("input", {})
    metadata = row.get("metadata", {})
    source_agent = str(metadata.get("source_agent", "orchestrator"))
    node_ids = sorted(agent_graph.nodes)
    node_index = {node_id: index for index, node_id in enumerate(node_ids)}
    previous_edge_weights = previous_edge_weights or _edge_weight_map(agent_graph)
    current_edge_weights = _edge_weight_map(agent_graph)
    relation_agreement = float(metadata.get("agreement_score", feature_dict.get("agreement_score", 0.0)))
    relation_disagreement = float(feature_dict.get("contradiction_score", 0.0))
    relation_support = float(feature_dict.get("support_strength", 0.0))
    relation_contradiction = float(feature_dict.get("contradiction_score", 0.0))
    citation_reuse_indicator = 1.0 if _citation_reuse_count(row) > 0.0 else 0.0
    source_overlap = 1.0 if _source_reuse_count(row) > 0.0 else 0.0

    edge_index: list[list[int]] = []
    edge_features: list[list[float]] = []
    for source, target, attributes in sorted(agent_graph.edges(data=True)):
        current_weight = float(attributes.get("weight", 0.0))
        previous_weight = float(previous_edge_weights.get((source, target), current_weight))
        status = str(attributes.get("status", "active"))
        edge_index.append([node_index[source], node_index[target]])
        edge_features.append(
            [
                current_weight,
                previous_weight,
                round(current_weight - previous_weight, 3),
                1.0 if source in productive_agents else 0.0,
                1.0 if target in productive_agents else 0.0,
                1.0 if source in risk_agents else 0.0,
                1.0 if target in risk_agents else 0.0,
                1.0,
                relation_agreement if source == source_agent or target == source_agent else 0.0,
                relation_disagreement if source == "critic" or target == "critic" else 0.0,
                relation_support if source in productive_agents or target in productive_agents else 0.0,
                relation_contradiction if source in risk_agents or target in risk_agents or source == "critic" or target == "critic" else 0.0,
                citation_reuse_indicator if source == source_agent else 0.0,
                float(feature_dict.get("confidence", 0.0)),
                source_overlap if source == source_agent or target == source_agent else 0.0,
                citation_reuse_indicator,
                1.0 if previous_weight > 0.05 else 0.0,
                1.0 if status == "active" else 0.0,
                1.0 if status == "failure_pressure" else 0.0,
            ]
        )
    return edge_index, edge_features, current_edge_weights


def _node_delta_label(*, current_weight: float, next_weight: float, outgoing_after: float) -> str:
    delta = next_weight - current_weight
    if next_weight <= QUARANTINE_NODE_WEIGHT_THRESHOLD or outgoing_after <= QUARANTINE_EDGE_WEIGHT_THRESHOLD:
        return "quarantine"
    if delta > NODE_DELTA_EPSILON:
        return "amplify"
    if delta < -NODE_DELTA_EPSILON:
        return "dampen"
    return "preserve"


def _edge_delta_label(*, current_weight: float, next_weight: float) -> str:
    delta = next_weight - current_weight
    if delta > EDGE_DELTA_EPSILON:
        return "increase"
    if delta < -EDGE_DELTA_EPSILON:
        return "decrease"
    return "preserve"


def build_runtime_safe_graph_records(
    rows: list[dict[str, Any]],
    *,
    apply_runtime_equivalent_pressure: bool = True,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for trajectory_id, ordered_rows in _sorted_rows_by_trajectory(rows).items():
        first_metadata = ordered_rows[0].get("metadata", {})
        agents = first_metadata.get("agents")
        agent_graph = create_agent_graph(agents=agents, episode_id=trajectory_id)
        previous_node_weights = _node_weight_map(agent_graph)
        previous_edge_weights = _edge_weight_map(agent_graph)
        for row in ordered_rows:
            metadata = row.get("metadata", {})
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

            next_graph = deepcopy(agent_graph)
            apply_topology_action(
                next_graph,
                action_label=str(row.get("target", {}).get("topology_action", "preserve")),
                productive_agents=productive_agents,
                harmful_agents=risk_agents,
            )
            next_node_weights = _node_weight_map(next_graph)
            next_edge_weights = _edge_weight_map(next_graph)
            next_outgoing_weights = _outgoing_weights(next_graph)

            current_node_weight_list = [current_node_weights[node_id] for node_id in node_ids]
            next_node_weight_list = [next_node_weights[node_id] for node_id in node_ids]
            node_weight_deltas = [round(next_value - current_value, 3) for current_value, next_value in zip(current_node_weight_list, next_node_weight_list)]
            node_delta_labels = [
                _node_delta_label(
                    current_weight=current_node_weights[node_id],
                    next_weight=next_node_weights[node_id],
                    outgoing_after=float(next_outgoing_weights.get(node_id, 0.0)),
                )
                for node_id in node_ids
            ]

            edge_key_order = [(node_ids[source], node_ids[target]) for source, target in edge_index]
            current_edge_weight_list = [current_edge_weights[edge_key] for edge_key in edge_key_order]
            next_edge_weight_list = [next_edge_weights[edge_key] for edge_key in edge_key_order]
            edge_weight_deltas = [round(next_value - current_value, 3) for current_value, next_value in zip(current_edge_weight_list, next_edge_weight_list)]
            edge_delta_labels = [
                _edge_delta_label(current_weight=current_value, next_weight=next_value)
                for current_value, next_value in zip(current_edge_weight_list, next_edge_weight_list)
            ]

            record = {
                "graph_id": f"{trajectory_id}::timestep:{int(metadata.get('timestep', metadata.get('turn', 0)))}",
                "trajectory_id": trajectory_id,
                "episode_id": str(metadata.get("episode_id", trajectory_id)),
                "dataset": str(metadata.get("dataset_source", metadata.get("dataset", ""))),
                "failure_mode": str(metadata.get("failure_mode", "")),
                "timestep": int(metadata.get("timestep", metadata.get("turn", 0))),
                "node_ids": node_ids,
                "node_features": node_features,
                "node_feature_names": list(NODE_FEATURE_NAMES),
                "edge_index": edge_index,
                "edge_features": edge_features,
                "edge_feature_names": list(EDGE_FEATURE_NAMES),
                "graph_level_topology_action_label": str(row.get("target", {}).get("topology_action", "preserve")),
                "labels": {
                    "graph_level_topology_action_label": str(row.get("target", {}).get("topology_action", "preserve")),
                    "current_node_weights": current_node_weight_list,
                    "next_node_weights": next_node_weight_list,
                    "node_weight_deltas": node_weight_deltas,
                    "node_delta_labels": node_delta_labels,
                    "current_edge_weights": current_edge_weight_list,
                    "next_edge_weights": next_edge_weight_list,
                    "edge_weight_deltas": edge_weight_deltas,
                    "edge_delta_labels": edge_delta_labels,
                    "delta_thresholds": {
                        "node_delta_epsilon": NODE_DELTA_EPSILON,
                        "edge_delta_epsilon": EDGE_DELTA_EPSILON,
                        "quarantine_node_weight_threshold": QUARANTINE_NODE_WEIGHT_THRESHOLD,
                        "quarantine_edge_weight_threshold": QUARANTINE_EDGE_WEIGHT_THRESHOLD,
                    },
                },
                "metadata": {
                    "feature_schema_version": RUNTIME_SAFE_GRAPH_DATASET_VERSION,
                    "topology_feature_source": "runtime_safe_replay",
                    "perturbation_applied": bool(apply_runtime_equivalent_pressure and perturbation_type != "none"),
                    "perturbation_type": perturbation_type,
                    "source_agent": str(metadata.get("source_agent", "")),
                    "checkpoint_reason": str(metadata.get("checkpoint_reason", "")),
                    "productive_agents_observed": productive_agents,
                    "risk_agents_observed": risk_agents,
                },
            }
            records.append(record)

            agent_graph = next_graph
            previous_node_weights = current_node_weights
            previous_edge_weights = current_edge_weights
    return records


def leakage_check(records: list[dict[str, Any]]) -> dict[str, Any]:
    offending_node_features = [
        name
        for name in NODE_FEATURE_NAMES
        if name in FORBIDDEN_INPUT_FEATURE_NAMES or any(substring in name for substring in FORBIDDEN_INPUT_SUBSTRINGS)
    ]
    offending_edge_features = [
        name
        for name in EDGE_FEATURE_NAMES
        if name in FORBIDDEN_INPUT_FEATURE_NAMES or any(substring in name for substring in FORBIDDEN_INPUT_SUBSTRINGS)
    ]
    return {
        "passed": not offending_node_features and not offending_edge_features,
        "offending_node_features": offending_node_features,
        "offending_edge_features": offending_edge_features,
        "forbidden_exact_names": sorted(FORBIDDEN_INPUT_FEATURE_NAMES),
        "forbidden_substrings": list(FORBIDDEN_INPUT_SUBSTRINGS),
        "records_checked": len(records),
    }


def _missing_fraction(values: list[Any]) -> float:
    if not values:
        return 0.0
    missing = sum(1 for value in values if value is None)
    return round(missing / len(values), 6)


def _near_constant(values: list[float]) -> bool:
    if not values:
        return True
    first = values[0]
    return all(fabs(value - first) < 1e-9 for value in values[1:])


def audit_runtime_safe_graph_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    graph_action_counts = Counter(record["graph_level_topology_action_label"] for record in records)
    node_delta_counts = Counter(
        label
        for record in records
        for label in record.get("labels", {}).get("node_delta_labels", [])
    )
    edge_delta_counts = Counter(
        label
        for record in records
        for label in record.get("labels", {}).get("edge_delta_labels", [])
    )
    node_feature_values: dict[str, list[float]] = {name: [] for name in NODE_FEATURE_NAMES}
    edge_feature_values: dict[str, list[float]] = {name: [] for name in EDGE_FEATURE_NAMES}
    for record in records:
        for node_row in record["node_features"]:
            for name, value in zip(NODE_FEATURE_NAMES, node_row):
                node_feature_values[name].append(float(value))
        for edge_row in record["edge_features"]:
            for name, value in zip(EDGE_FEATURE_NAMES, edge_row):
                edge_feature_values[name].append(float(value))

    leakage = leakage_check(records)
    return {
        "dataset_version": RUNTIME_SAFE_GRAPH_DATASET_VERSION,
        "graph_record_count": len(records),
        "trajectory_count": len({record["trajectory_id"] for record in records}),
        "average_nodes_per_graph": round(mean(len(record["node_ids"]) for record in records), 3) if records else 0.0,
        "average_edges_per_graph": round(mean(len(record["edge_index"]) for record in records), 3) if records else 0.0,
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "node_feature_count": len(NODE_FEATURE_NAMES),
        "edge_feature_names": list(EDGE_FEATURE_NAMES),
        "edge_feature_count": len(EDGE_FEATURE_NAMES),
        "graph_level_action_label_distribution": dict(sorted(graph_action_counts.items())),
        "node_delta_label_distribution": dict(sorted(node_delta_counts.items())),
        "edge_delta_label_distribution": dict(sorted(edge_delta_counts.items())),
        "node_feature_missing_fraction": {
            name: _missing_fraction(node_feature_values[name]) for name in NODE_FEATURE_NAMES
        },
        "edge_feature_missing_fraction": {
            name: _missing_fraction(edge_feature_values[name]) for name in EDGE_FEATURE_NAMES
        },
        "near_constant_node_features": [
            name for name in NODE_FEATURE_NAMES if _near_constant(node_feature_values[name])
        ],
        "near_constant_edge_features": [
            name for name in EDGE_FEATURE_NAMES if _near_constant(edge_feature_values[name])
        ],
        "leakage_check": leakage,
        "delta_labels_available": bool(node_delta_counts or edge_delta_counts),
        "delta_labels_meaningful": {
            "node_non_preserve_fraction": round(
                0.0
                if not node_delta_counts
                else 1.0 - (node_delta_counts.get("preserve", 0) / max(1, sum(node_delta_counts.values()))),
                3,
            ),
            "edge_non_preserve_fraction": round(
                0.0
                if not edge_delta_counts
                else 1.0 - (edge_delta_counts.get("preserve", 0) / max(1, sum(edge_delta_counts.values()))),
                3,
            ),
        },
        "delta_thresholds": {
            "node_delta_epsilon": NODE_DELTA_EPSILON,
            "edge_delta_epsilon": EDGE_DELTA_EPSILON,
            "quarantine_node_weight_threshold": QUARANTINE_NODE_WEIGHT_THRESHOLD,
            "quarantine_edge_weight_threshold": QUARANTINE_EDGE_WEIGHT_THRESHOLD,
        },
    }


def dataset_schema() -> dict[str, Any]:
    return {
        "dataset_version": RUNTIME_SAFE_GRAPH_DATASET_VERSION,
        "required_graph_record_fields": sorted(REQUIRED_GRAPH_RECORD_FIELDS),
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "edge_feature_names": list(EDGE_FEATURE_NAMES),
        "forbidden_input_feature_names": sorted(FORBIDDEN_INPUT_FEATURE_NAMES),
        "forbidden_input_substrings": list(FORBIDDEN_INPUT_SUBSTRINGS),
        "delta_thresholds": {
            "node_delta_epsilon": NODE_DELTA_EPSILON,
            "edge_delta_epsilon": EDGE_DELTA_EPSILON,
            "quarantine_node_weight_threshold": QUARANTINE_NODE_WEIGHT_THRESHOLD,
            "quarantine_edge_weight_threshold": QUARANTINE_EDGE_WEIGHT_THRESHOLD,
        },
        "labels": {
            "graph_level": ["preserve", "amplify_productive", "dampen_harmful", "rebalance", "quarantine_outlier"],
            "node_delta_labels": ["amplify", "preserve", "dampen", "quarantine"],
            "edge_delta_labels": ["increase", "preserve", "decrease"],
        },
    }


def build_runtime_safe_graph_dataset(
    *,
    input_path: str | Path = "data/training_rows_real_v5_1_topology_aligned.jsonl",
    output_path: str | Path = "data/runtime_safe_graphs_topology.jsonl",
    schema_path: str | Path = "data/runtime_safe_graphs_topology_schema.json",
    audit_dir: str | Path = "results/runtime_safe_graph_dataset_audit",
    apply_runtime_equivalent_pressure: bool = True,
) -> dict[str, Any]:
    rows = read_jsonl(input_path)
    records = build_runtime_safe_graph_records(
        rows,
        apply_runtime_equivalent_pressure=apply_runtime_equivalent_pressure,
    )
    write_jsonl(output_path, records)
    Path(schema_path).write_text(json.dumps(dataset_schema(), indent=2, sort_keys=True), encoding="utf-8")
    audit = audit_runtime_safe_graph_records(records)
    audit_path = Path(audit_dir)
    audit_path.mkdir(parents=True, exist_ok=True)
    (audit_path / "audit_summary.json").write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    (audit_path / "label_distributions.json").write_text(
        json.dumps(
            {
                "graph_level_action_label_distribution": audit["graph_level_action_label_distribution"],
                "node_delta_label_distribution": audit["node_delta_label_distribution"],
                "edge_delta_label_distribution": audit["edge_delta_label_distribution"],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (audit_path / "schema_snapshot.json").write_text(
        json.dumps(dataset_schema(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {
        "input_rows": len(rows),
        "graph_records": len(records),
        "output_path": str(output_path),
        "schema_path": str(schema_path),
        "audit_dir": str(audit_path),
        "audit_summary": audit,
    }
