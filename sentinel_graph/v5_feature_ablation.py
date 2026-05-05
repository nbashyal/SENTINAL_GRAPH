"""Feature-group audit and mask helpers for V5.2 topology ablations."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any


INFLUENCE_WEIGHT_FEATURES = {
    "max_agent_weight",
    "dominant_agent_ratio",
    "influence_entropy",
    "influence_weight_variance",
    "harmful_agent_weight_share",
    "productive_agent_weight_share",
    "critic_agent_weight_share",
    "max_outgoing_influence",
    "repeated_source_influence",
    "weight_change_since_last_round",
    "evidence_supported_agent_ratio",
}

GRAPH_CONNECTIVITY_FEATURES = {
    "graph_density",
    "connected_component_count",
    "lambda_2_algebraic_connectivity",
    "trusted_core_lambda2",
}

EDGE_RELATION_FEATURES = {
    "agreement_edge_count",
    "disagreement_edge_count",
    "support_edge_count",
    "contradiction_edge_count",
    "agreement_score",
    "contradiction_score",
}

FAILURE_PRESSURE_OR_RISK_FEATURES = {
    "topology_false_consensus_risk",
    "topology_memory_write_risk",
    "topology_high_risk_agent_count",
    "false_consensus_risk",
    "memory_write_risk",
    "dominant_agent_risk",
    "high_risk_agent_count",
    "max_agent_risk",
    "mean_agent_risk",
    "max_claim_risk",
    "mean_claim_risk",
    "failure_mode_code",
    "loop_count",
    "repeated_loop_count",
    "no_new_evidence_rounds",
    "disputed",
    "disputed_claim_count",
}

NON_GRAPH_BASELINE_FEATURES = {
    "turn",
    "max_turns",
    "event_type_code",
    "source_agent_code",
    "token_cost_proxy",
    "claim_count",
    "claim_strength",
    "confidence",
    "support_strength",
    "average_support_score",
    "novelty_score",
    "average_evidence_novelty",
    "evidence_count",
    "unverified_claim_count",
    "pending_memory_writes",
    "memory_write_requested",
    "episode_success_score",
}


FEATURE_GROUPS = OrderedDict(
    [
        ("influence_weight_features", INFLUENCE_WEIGHT_FEATURES),
        ("graph_connectivity_features", GRAPH_CONNECTIVITY_FEATURES),
        ("edge_relation_features", EDGE_RELATION_FEATURES),
        ("failure_pressure_or_risk_features", FAILURE_PRESSURE_OR_RISK_FEATURES),
        ("non_graph_baseline_features", NON_GRAPH_BASELINE_FEATURES),
    ]
)


FEATURE_MASKS = OrderedDict(
    [
        ("full_v5_1_features", "all"),
        (
            "ablation_informed",
            {
                "include_groups": [
                    "edge_relation_features",
                    "failure_pressure_or_risk_features",
                    "non_graph_baseline_features",
                ]
            },
        ),
        (
            "graph_topology_only",
            {
                "include_groups": [
                    "influence_weight_features",
                    "graph_connectivity_features",
                    "edge_relation_features",
                ]
            },
        ),
        ("influence_weights_only", {"include_groups": ["influence_weight_features"]}),
        ("edge_relation_only", {"include_groups": ["edge_relation_features"]}),
        ("non_graph_baseline_only", {"include_groups": ["non_graph_baseline_features"]}),
        ("full_without_influence_weights", {"exclude_groups": ["influence_weight_features"]}),
        ("full_without_connectivity", {"exclude_groups": ["graph_connectivity_features"]}),
        ("full_without_edge_relations", {"exclude_groups": ["edge_relation_features"]}),
        ("full_without_failure_pressure_or_risk", {"exclude_groups": ["failure_pressure_or_risk_features"]}),
    ]
)


def categorize_feature_names(feature_names: list[str]) -> dict[str, list[str]]:
    categorized = {group_name: [] for group_name in FEATURE_GROUPS}
    uncategorized: list[str] = []
    for feature_name in sorted(feature_names):
        matched = False
        for group_name, group_features in FEATURE_GROUPS.items():
            if feature_name in group_features:
                categorized[group_name].append(feature_name)
                matched = True
                break
        if not matched:
            uncategorized.append(feature_name)
    categorized["uncategorized"] = uncategorized
    return categorized


def resolve_feature_mask(feature_names: list[str], mask_name: str) -> list[str]:
    if mask_name not in FEATURE_MASKS:
        raise ValueError(f"Unknown V5.2 feature mask: {mask_name}")
    mask_spec = FEATURE_MASKS[mask_name]
    if mask_spec == "all":
        return list(sorted(feature_names))

    selected = set(feature_names)
    if "include_groups" in mask_spec:
        included: set[str] = set()
        for group_name in mask_spec["include_groups"]:
            included.update(FEATURE_GROUPS[group_name])
        selected &= included
    if "exclude_groups" in mask_spec:
        excluded: set[str] = set()
        for group_name in mask_spec["exclude_groups"]:
            excluded.update(FEATURE_GROUPS[group_name])
        selected -= excluded
    return list(sorted(selected))


def describe_feature_mask(feature_names: list[str], mask_name: str) -> dict[str, Any]:
    selected = resolve_feature_mask(feature_names, mask_name)
    categorized = categorize_feature_names(selected)
    return {
        "mask_name": mask_name,
        "feature_count": len(selected),
        "selected_features": selected,
        "group_counts": {
            group_name: len(group_features)
            for group_name, group_features in categorized.items()
        },
    }
