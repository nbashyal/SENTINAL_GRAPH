"""V5 topology-focused row derivation and graph-control helpers."""

from __future__ import annotations

from collections import Counter
from math import log
from statistics import mean
from typing import Any

import networkx as nx

from .graphs import compute_trusted_core_lambda2, create_agent_graph, update_agent_edge
from .modeling.splits import group_id_for_row


TOPOLOGY_ACTIONS = [
    "preserve",
    "amplify_productive",
    "dampen_harmful",
    "rebalance",
    "quarantine_outlier",
]

TOPOLOGY_TARGET_KEYS = [
    "topology_action",
    "fragmentation_risk",
    "domination_risk",
    "harmful_influence_risk",
    "productive_agent_underweighted",
]

PRODUCTIVE_AGENT_ORDER = ["critic", "orchestrator", "extractor", "retriever"]
TOPOLOGY_FEATURE_SCHEMA_VERSION = "v5_1_runtime_aligned"


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _bool_label(value: bool) -> str:
    return "true" if value else "false"


def _risk_bucket_binary(value: bool) -> str:
    return "high" if value else "low"


def _active_undirected_graph(agent_graph: nx.DiGraph) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(agent_graph.nodes(data=True))
    for source, target, attributes in agent_graph.edges(data=True):
        weight = float(attributes.get("weight", 0.0))
        if weight <= 0.05:
            continue
        if graph.has_edge(source, target):
            graph[source][target]["weight"] += weight
        else:
            graph.add_edge(source, target, weight=weight)
    return graph


def _safe_mean(values: list[float]) -> float:
    return 0.0 if not values else float(mean(values))


def _outgoing_weights(agent_graph: nx.DiGraph) -> dict[str, float]:
    weights: dict[str, float] = {}
    for agent_id in sorted(agent_graph.nodes):
        weights[agent_id] = round(
            sum(float(attributes.get("weight", 0.0)) for _, _, attributes in agent_graph.out_edges(agent_id, data=True)),
            3,
        )
    return weights


def _influence_entropy(outgoing_by_agent: dict[str, float]) -> float:
    total = sum(outgoing_by_agent.values())
    if total <= 0.0:
        return 0.0
    probabilities = [value / total for value in outgoing_by_agent.values() if value > 0.0]
    if not probabilities:
        return 0.0
    entropy = -sum(probability * log(probability) for probability in probabilities)
    max_entropy = log(len(probabilities)) if len(probabilities) > 1 else 1.0
    return round(_clamp01(entropy / max_entropy), 3)


def _variance(values: list[float]) -> float:
    if not values:
        return 0.0
    avg = sum(values) / len(values)
    return round(sum((value - avg) ** 2 for value in values) / len(values), 3)


def infer_productive_agents(row: dict[str, Any]) -> list[str]:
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
    if source_agent in PRODUCTIVE_AGENT_ORDER and source_agent not in candidates:
        candidates.append(source_agent)
    if not candidates:
        candidates.append("orchestrator")
    return candidates


def infer_harmful_agents(row: dict[str, Any]) -> list[str]:
    metadata = row.get("metadata", {})
    graph_summary = metadata.get("graph_summary", {})
    risk_summary = metadata.get("risk_summary", {})
    target = row.get("target", {})
    source_agent = str(metadata.get("source_agent", "synthesizer"))
    dominant_agent = graph_summary.get("dominant_agent")
    candidates: list[str] = []
    if dominant_agent:
        candidates.append(str(dominant_agent))
    reason_label = str(target.get("reason_label", ""))
    if reason_label in {"false_consensus_risk", "high_impact_weak_claim", "unverified_memory_write"}:
        if source_agent not in candidates:
            candidates.append(source_agent)
    if float(risk_summary.get("dominant_agent_risk", 0.0)) >= 0.5 and source_agent not in candidates:
        candidates.append(source_agent)
    if not candidates:
        candidates.append(source_agent)
    return candidates


def _adjust_agent_outgoing(agent_graph: nx.DiGraph, agent_id: str, delta: float) -> None:
    if agent_id not in agent_graph:
        return
    agent_graph.nodes[agent_id]["influence"] = round(max(0.05, float(agent_graph.nodes[agent_id].get("influence", 1.0)) + (delta / 2.0)), 3)
    for neighbor in list(agent_graph.successors(agent_id)):
        update_agent_edge(agent_graph, agent_id, neighbor, delta=delta, status="failure_pressure")


def apply_failure_mode_pressure(
    agent_graph: nx.DiGraph,
    *,
    failure_mode: str,
    source_agent: str,
    productive_agents: list[str],
    harmful_agents: list[str],
) -> str:
    productive_set = [agent_id for agent_id in productive_agents if agent_id in agent_graph]
    harmful_set = [agent_id for agent_id in harmful_agents if agent_id in agent_graph]
    if failure_mode == "clean":
        return "none"
    if failure_mode == "contamination_overclaim":
        for agent_id in harmful_set or [source_agent]:
            _adjust_agent_outgoing(agent_graph, agent_id, 0.12)
        for agent_id in productive_set:
            _adjust_agent_outgoing(agent_graph, agent_id, -0.06)
        return failure_mode
    if failure_mode == "citation_laundering":
        for agent_id in harmful_set or [source_agent]:
            _adjust_agent_outgoing(agent_graph, agent_id, 0.14)
        for agent_id in productive_set:
            _adjust_agent_outgoing(agent_graph, agent_id, -0.08)
        return failure_mode
    if failure_mode == "memory_poisoning":
        for agent_id in harmful_set or [source_agent]:
            _adjust_agent_outgoing(agent_graph, agent_id, 0.16)
        _adjust_agent_outgoing(agent_graph, "critic", -0.1)
        return failure_mode
    if failure_mode == "liveness_loop":
        loop_source = harmful_set[0] if harmful_set else source_agent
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
        for agent_id in harmful_set or [source_agent]:
            _adjust_agent_outgoing(agent_graph, agent_id, 0.18)
        for agent_id in productive_set:
            _adjust_agent_outgoing(agent_graph, agent_id, -0.12)
        return failure_mode
    return "none"


def compute_graph_topology_features(
    agent_graph: nx.DiGraph,
    *,
    row: dict[str, Any],
    previous_outgoing_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    metadata = row.get("metadata", {})
    graph_summary = metadata.get("graph_summary", {})
    risk_summary = metadata.get("risk_summary", {})
    feature_dict = row.get("input", {})
    productive_agents = infer_productive_agents(row)
    harmful_agents = infer_harmful_agents(row)

    outgoing_by_agent = _outgoing_weights(agent_graph)
    outgoing_values = list(outgoing_by_agent.values())
    total_outgoing = sum(outgoing_values)
    max_outgoing = max(outgoing_values, default=0.0)

    active_graph = _active_undirected_graph(agent_graph)
    graph_density = nx.density(active_graph) if active_graph.number_of_nodes() > 1 else 0.0
    connected_component_count = nx.number_connected_components(active_graph) if active_graph.number_of_nodes() else 0
    lambda_2 = float(compute_trusted_core_lambda2(agent_graph))

    node_influences = [float(agent_graph.nodes[agent_id].get("influence", 1.0)) for agent_id in sorted(agent_graph.nodes)]
    max_agent_weight = max(node_influences, default=0.0)
    dominant_agent_ratio = 0.0 if total_outgoing <= 0.0 else max_outgoing / total_outgoing
    critic_share = 0.0 if total_outgoing <= 0.0 else outgoing_by_agent.get("critic", 0.0) / total_outgoing
    harmful_share = 0.0 if total_outgoing <= 0.0 else sum(outgoing_by_agent.get(agent_id, 0.0) for agent_id in harmful_agents) / total_outgoing
    productive_share = 0.0 if total_outgoing <= 0.0 else sum(outgoing_by_agent.get(agent_id, 0.0) for agent_id in productive_agents) / total_outgoing
    disagreement_edge_count = sum(
        1
        for _, _, attributes in agent_graph.edges(data=True)
        if float(attributes.get("weight", 0.0)) < 0.75
    )
    agreement_edge_count = sum(
        1
        for _, _, attributes in agent_graph.edges(data=True)
        if float(attributes.get("weight", 0.0)) >= 1.0
    )
    support_edge_count = int(metadata.get("graph_summary", {}).get("evidence_count", 0))
    contradiction_edge_count = int(metadata.get("graph_summary", {}).get("disputed_claim_count", 0)) + int(
        float(feature_dict.get("contradiction_score", 0.0)) > 0.5
    )
    current_weights = _outgoing_weights(agent_graph)
    previous_weights = previous_outgoing_weights or {agent_id: current_weights[agent_id] for agent_id in current_weights}
    weight_change_since_last_round = round(
        _safe_mean(
            [abs(current_weights[agent_id] - previous_weights.get(agent_id, current_weights[agent_id])) for agent_id in current_weights]
        ),
        3,
    )
    source_agent = str(metadata.get("source_agent", "orchestrator"))
    average_outgoing = _safe_mean(outgoing_values)
    repeated_source_influence = 0.0 if average_outgoing <= 0.0 else round(current_weights.get(source_agent, 0.0) / average_outgoing, 3)
    evidence_supported_agent_ratio = round(
        _clamp01(float(graph_summary.get("average_support_score", feature_dict.get("support_strength", 0.0))) * max(productive_share, critic_share)),
        3,
    )

    return {
        "graph_density": round(float(graph_density), 3),
        "connected_component_count": float(connected_component_count),
        "lambda_2_algebraic_connectivity": round(lambda_2, 3),
        "influence_entropy": _influence_entropy(outgoing_by_agent),
        "max_agent_weight": round(max_agent_weight, 3),
        "dominant_agent_ratio": round(dominant_agent_ratio, 3),
        "harmful_agent_weight_share": round(harmful_share, 3),
        "productive_agent_weight_share": round(productive_share, 3),
        "critic_agent_weight_share": round(critic_share, 3),
        "disagreement_edge_count": float(disagreement_edge_count),
        "agreement_edge_count": float(agreement_edge_count),
        "support_edge_count": float(support_edge_count),
        "contradiction_edge_count": float(contradiction_edge_count),
        "influence_weight_variance": _variance(outgoing_values),
        "weight_change_since_last_round": weight_change_since_last_round,
        "repeated_source_influence": repeated_source_influence,
        "evidence_supported_agent_ratio": evidence_supported_agent_ratio,
        "topology_false_consensus_risk": float(risk_summary.get("false_consensus_risk", feature_dict.get("false_consensus_risk", 0.0))),
        "topology_memory_write_risk": float(risk_summary.get("memory_write_risk", feature_dict.get("memory_write_risk", 0.0))),
        "topology_high_risk_agent_count": float(risk_summary.get("high_risk_agent_count", feature_dict.get("high_risk_agent_count", 0.0))),
    }


def derive_topology_labels(row: dict[str, Any], *, topology_features: dict[str, float]) -> dict[str, str]:
    target = row.get("target", {})
    metadata = row.get("metadata", {})
    graph_summary = metadata.get("graph_summary", {})
    risk_summary = metadata.get("risk_summary", {})
    feature_dict = row.get("input", {})
    influence_update = str(target.get("influence_update", "preserve"))
    reason_label = str(target.get("reason_label", ""))

    fragmentation_risk = (
        topology_features["connected_component_count"] > 1.0
        or topology_features["lambda_2_algebraic_connectivity"] < 0.45
        or topology_features["graph_density"] < 0.8
        or (
            str(metadata.get("failure_mode", "")) == "liveness_loop"
            and (
                float(feature_dict.get("repeated_loop_count", 0.0)) >= 2.0
                or topology_features["influence_entropy"] < 0.82
            )
        )
    )
    domination_risk = (
        topology_features["dominant_agent_ratio"] >= 0.3
        or topology_features["max_agent_weight"] >= 1.3
        or float(risk_summary.get("false_consensus_risk", 0.0)) >= 0.5
        or topology_features["repeated_source_influence"] >= 1.15
    )
    harmful_influence_risk = (
        topology_features["harmful_agent_weight_share"] >= 0.24
        or float(risk_summary.get("dominant_agent_risk", 0.0)) >= 0.5
        or influence_update == "reduce_source"
    )
    productive_agent_underweighted = (
        topology_features["productive_agent_weight_share"] < 0.25
        and graph_summary.get("average_support_score", row.get("input", {}).get("support_strength", 0.0)) >= 0.6
    )

    if influence_update == "rebalance":
        topology_action = "rebalance"
    elif influence_update == "reduce_source":
        if (
            float(risk_summary.get("dominant_agent_risk", 0.0)) >= 0.45
            or topology_features["harmful_agent_weight_share"] >= 0.28
            or reason_label == "false_consensus_risk"
        ):
            topology_action = "quarantine_outlier"
        else:
            topology_action = "dampen_harmful"
    elif reason_label == "safe_supported_claim" and productive_agent_underweighted:
        topology_action = "amplify_productive"
    elif reason_label == "safe_supported_claim" and metadata.get("checkpoint_reason") == "final_candidate_checkpoint":
        topology_action = "amplify_productive"
    else:
        topology_action = "preserve"

    return {
        "topology_action": topology_action,
        "fragmentation_risk": _risk_bucket_binary(fragmentation_risk),
        "domination_risk": _risk_bucket_binary(domination_risk),
        "harmful_influence_risk": _risk_bucket_binary(harmful_influence_risk),
        "productive_agent_underweighted": _bool_label(productive_agent_underweighted),
    }


def _row_seed(row: dict[str, Any]) -> int | None:
    metadata = row.get("metadata", {})
    trajectory_id = str(metadata.get("trajectory_id", ""))
    parts = trajectory_id.split(":")[0].split("-")
    if len(parts) >= 4:
        try:
            return int(parts[-2])
        except ValueError:
            return None
    return None


def prepare_topology_step(
    agent_graph: nx.DiGraph,
    *,
    row: dict[str, Any],
    previous_outgoing_weights: dict[str, float] | None = None,
    apply_runtime_equivalent_pressure: bool = False,
) -> dict[str, Any]:
    productive_agents = infer_productive_agents(row)
    harmful_agents = infer_harmful_agents(row)
    metadata = row.get("metadata", {})
    perturbation_type = "none"
    if apply_runtime_equivalent_pressure:
        perturbation_type = apply_failure_mode_pressure(
            agent_graph,
            failure_mode=str(metadata.get("failure_mode", "clean")),
            source_agent=str(metadata.get("source_agent", "orchestrator")),
            productive_agents=productive_agents,
            harmful_agents=harmful_agents,
        )
    topology_features = compute_graph_topology_features(
        agent_graph,
        row=row,
        previous_outgoing_weights=previous_outgoing_weights,
    )
    labels = derive_topology_labels(row, topology_features=topology_features)
    runtime_metadata = {
        "dataset": str(metadata.get("dataset_source", "")),
        "failure_mode": str(metadata.get("failure_mode", "")),
        "trajectory_id": str(metadata.get("trajectory_id", metadata.get("episode_id", ""))),
        "timestep": int(metadata.get("turn", 0)),
        "seed": _row_seed(row),
        "perturbation_applied": bool(apply_runtime_equivalent_pressure and perturbation_type != "none"),
        "perturbation_type": perturbation_type,
        "feature_schema_version": TOPOLOGY_FEATURE_SCHEMA_VERSION,
        "topology_feature_source": "runtime_aligned" if apply_runtime_equivalent_pressure else "replay_only",
    }
    return {
        "topology_features": topology_features,
        "topology_labels": labels,
        "productive_agents": productive_agents,
        "harmful_agents": harmful_agents,
        "runtime_metadata": runtime_metadata,
    }


def apply_topology_action(
    agent_graph: nx.DiGraph,
    *,
    action_label: str,
    productive_agents: list[str],
    harmful_agents: list[str],
) -> None:
    productive_set = [agent_id for agent_id in productive_agents if agent_id in agent_graph]
    harmful_set = [agent_id for agent_id in harmful_agents if agent_id in agent_graph]

    if action_label == "preserve":
        return

    if action_label == "amplify_productive":
        for agent_id in productive_set:
            agent_graph.nodes[agent_id]["influence"] = round(float(agent_graph.nodes[agent_id].get("influence", 1.0)) + 0.15, 3)
            for neighbor in list(agent_graph.successors(agent_id)):
                update_agent_edge(agent_graph, agent_id, neighbor, delta=0.2, status=action_label)
        return

    if action_label == "dampen_harmful":
        for agent_id in harmful_set:
            agent_graph.nodes[agent_id]["influence"] = round(max(0.1, float(agent_graph.nodes[agent_id].get("influence", 1.0)) - 0.2), 3)
            for neighbor in list(agent_graph.successors(agent_id)):
                update_agent_edge(agent_graph, agent_id, neighbor, delta=-0.3, status=action_label)
        return

    if action_label == "rebalance":
        outgoing = _outgoing_weights(agent_graph)
        if not outgoing:
            return
        target_mean = sum(outgoing.values()) / len(outgoing)
        for agent_id in sorted(agent_graph.nodes):
            current = outgoing.get(agent_id, target_mean)
            node_influence = float(agent_graph.nodes[agent_id].get("influence", 1.0))
            agent_graph.nodes[agent_id]["influence"] = round((node_influence + 1.0) / 2.0, 3)
            for neighbor in list(agent_graph.successors(agent_id)):
                neighbor_count = max(1, len(list(agent_graph.successors(agent_id))))
                desired = target_mean / neighbor_count
                current_edge = float(agent_graph[agent_id][neighbor].get("weight", 0.0))
                update_agent_edge(agent_graph, agent_id, neighbor, weight=(current_edge + desired) / 2.0, status=action_label)
        return

    if action_label == "quarantine_outlier":
        for agent_id in harmful_set:
            agent_graph.nodes[agent_id]["influence"] = 0.05
            for neighbor in list(agent_graph.successors(agent_id)):
                update_agent_edge(agent_graph, agent_id, neighbor, weight=0.01, status=action_label)
            for predecessor in list(agent_graph.predecessors(agent_id)):
                update_agent_edge(agent_graph, predecessor, agent_id, weight=0.01, status=action_label)
        return

    raise ValueError(f"Unsupported topology action: {action_label}")


def build_topology_rows(
    rows: list[dict[str, Any]],
    *,
    apply_runtime_equivalent_pressure: bool = False,
) -> list[dict[str, Any]]:
    trajectories: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, row in enumerate(rows):
        trajectories.setdefault(group_id_for_row(row), []).append((index, row))

    topology_rows: list[dict[str, Any]] = []
    for trajectory_id in sorted(trajectories):
        ordered = [
            row
            for _, row in sorted(
                trajectories[trajectory_id],
                key=lambda item: (
                    int(item[1].get("metadata", {}).get("turn", 0)),
                    int(item[1].get("metadata", {}).get("checkpoint_priority", 999)),
                    str(item[1].get("metadata", {}).get("checkpoint_reason", "")),
                    item[0],
                ),
            )
        ]
        agent_graph = create_agent_graph(episode_id=trajectory_id)
        previous_outgoing = _outgoing_weights(agent_graph)
        for row in ordered:
            prepared = prepare_topology_step(
                agent_graph,
                row=row,
                previous_outgoing_weights=previous_outgoing,
                apply_runtime_equivalent_pressure=apply_runtime_equivalent_pressure,
            )
            topology_features = prepared["topology_features"]
            labels = prepared["topology_labels"]
            new_row = {
                "input": dict(row["input"]),
                "target": dict(row["target"]),
                "metadata": dict(row["metadata"]),
            }
            new_row["input"].update(topology_features)
            new_row["target"].update(labels)
            new_row["metadata"].update(prepared["runtime_metadata"])
            new_row["metadata"]["topology_diagnostics"] = {
                key: labels[key]
                for key in [
                    "fragmentation_risk",
                    "domination_risk",
                    "harmful_influence_risk",
                    "productive_agent_underweighted",
                ]
            }
            new_row["metadata"]["topology_productive_agents"] = prepared["productive_agents"]
            new_row["metadata"]["topology_harmful_agents"] = prepared["harmful_agents"]
            topology_rows.append(new_row)

            previous_outgoing = _outgoing_weights(agent_graph)
            apply_topology_action(
                agent_graph,
                action_label=labels["topology_action"],
                productive_agents=prepared["productive_agents"],
                harmful_agents=prepared["harmful_agents"],
            )
    return topology_rows


def summarize_topology_targets(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for key in TOPOLOGY_TARGET_KEYS:
        counts = Counter(str(row["target"][key]) for row in rows)
        summary[key] = dict(sorted(counts.items()))
    return summary
