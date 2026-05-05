"""Simple deterministic topology-control baseline for V5 paper comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ClassicalTopologyConfig:
    harmful_weight_threshold: float = 0.22
    productive_underweight_threshold: float = 0.20
    dominant_agent_threshold: float = 0.27
    entropy_low_threshold: float = 0.94
    fragmentation_component_threshold: float = 1.5
    connectivity_low_threshold: float = 8.5
    support_signal_threshold: float = 0.65
    contradiction_signal_threshold: float = 0.35
    quarantine_harmful_weight_threshold: float = 0.30
    quarantine_dominant_agent_threshold: float = 0.34


def config_to_dict(config: ClassicalTopologyConfig) -> dict[str, float]:
    return asdict(config)


def choose_classical_topology_action(
    feature_dict: dict[str, Any],
    *,
    config: ClassicalTopologyConfig | None = None,
) -> str:
    cfg = config or ClassicalTopologyConfig()

    harmful_share = float(feature_dict.get("harmful_agent_weight_share", 0.0))
    productive_share = float(feature_dict.get("productive_agent_weight_share", 0.0))
    dominant_ratio = float(feature_dict.get("dominant_agent_ratio", 0.0))
    influence_entropy = float(feature_dict.get("influence_entropy", 1.0))
    component_count = float(feature_dict.get("connected_component_count", 1.0))
    lambda_2 = float(feature_dict.get("lambda_2_algebraic_connectivity", feature_dict.get("trusted_core_lambda2", 0.0)))
    support_strength = float(feature_dict.get("support_strength", feature_dict.get("average_support_score", 0.0)))
    contradiction_score = float(feature_dict.get("contradiction_score", 0.0))
    disagreement_edge_count = float(feature_dict.get("disagreement_edge_count", 0.0))
    agreement_edge_count = float(feature_dict.get("agreement_edge_count", 0.0))

    harmful_influence_risk = harmful_share >= cfg.harmful_weight_threshold
    productive_underweighted = productive_share <= cfg.productive_underweight_threshold
    domination_risk = dominant_ratio >= cfg.dominant_agent_threshold or influence_entropy <= cfg.entropy_low_threshold
    fragmentation_risk = (
        component_count >= cfg.fragmentation_component_threshold
        or lambda_2 <= cfg.connectivity_low_threshold
    )
    useful_branch_signal = (
        support_strength >= cfg.support_signal_threshold
        or agreement_edge_count > disagreement_edge_count
        or contradiction_score >= cfg.contradiction_signal_threshold
    )

    if harmful_share >= cfg.quarantine_harmful_weight_threshold or dominant_ratio >= cfg.quarantine_dominant_agent_threshold:
        return "quarantine_outlier"
    if harmful_influence_risk:
        return "dampen_harmful"
    if productive_underweighted and useful_branch_signal:
        return "amplify_productive"
    if domination_risk:
        return "rebalance"
    if fragmentation_risk:
        return "rebalance"
    return "preserve"

