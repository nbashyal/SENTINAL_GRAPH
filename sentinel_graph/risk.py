"""Deterministic risk heuristics for controller checkpoints."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import networkx as nx

from .schemas import Claim, ClaimDisposition, ControllerState, Event, EventType


def _clamp_risk(value: float) -> float:
    return round(min(1.0, max(0.0, float(value))), 3)


def _mean(values: Iterable[float]) -> float:
    items = [float(value) for value in values]
    if not items:
        return 0.0
    return sum(items) / len(items)


def _count_claim_edge_types(claim_graph: nx.DiGraph | None, claim_id: str) -> dict[str, int]:
    counts = {"supports": 0, "contradicts": 0, "critic_flags": 0}
    if claim_graph is None or not claim_graph.has_node(claim_id):
        return counts

    for _, _, attributes in claim_graph.in_edges(claim_id, data=True):
        edge_type = attributes.get("edge_type")
        if edge_type in counts:
            counts[edge_type] += 1
    return counts


def _agent_claim_ids(claim_graph: nx.DiGraph | None, agent_id: str) -> list[str]:
    if claim_graph is None or not claim_graph.has_node(agent_id):
        return []

    claim_ids: list[str] = []
    for _, target, attributes in claim_graph.out_edges(agent_id, data=True):
        if attributes.get("edge_type") == "proposed_by" and claim_graph.nodes[target].get("node_type") == "claim":
            claim_ids.append(target)
    return claim_ids


def _count_repeated_unsupported_claims(
    claim_id: str,
    recent_events: Iterable[Event] | None,
    claim_lookup: Mapping[str, Claim] | None = None,
) -> int:
    if not recent_events:
        return 0

    claim = claim_lookup.get(claim_id) if claim_lookup is not None else None
    if claim is not None:
        is_unsupported = (
            claim.support_score < 0.75 or claim.disposition != ClaimDisposition.SUPPORTED
        )
    else:
        is_unsupported = True

    if not is_unsupported:
        return 0

    count = 0
    for event in recent_events:
        if event.claim_id != claim_id:
            continue
        if event.event_type == EventType.CLAIM_PROPOSAL:
            count += 1
    return count


def score_claim_risk(
    claim: Claim,
    claim_graph: nx.DiGraph | None = None,
    recent_events: Iterable[Event] | None = None,
    *,
    memory_write_requested: bool = False,
    claim_strength: float | None = None,
    resolved_by_critic: bool | None = None,
) -> float:
    support_score = min(1.0, max(0.0, float(claim.support_score)))
    low_support = 1.0 - support_score

    evidence_count = len(claim.evidence_ids)
    if evidence_count == 0:
        low_evidence = 1.0
    elif evidence_count == 1:
        low_evidence = 0.5
    else:
        low_evidence = 0.0

    edge_counts = _count_claim_edge_types(claim_graph, claim.claim_id)
    contradicted = 1.0 if edge_counts["contradicts"] > 0 else 0.0
    critic_flagged = 1.0 if edge_counts["critic_flags"] > 0 else 0.0
    disputed = 1.0 if claim.disposition == ClaimDisposition.DISPUTED else 0.0

    repeated_count = _count_repeated_unsupported_claims(
        claim.claim_id,
        recent_events,
        claim_lookup={claim.claim_id: claim},
    )
    repeated_unsupported = min(1.0, max(0, repeated_count - 1) / 2.0)

    high_strength_low_support = 0.0
    if claim_strength is not None:
        clamped_strength = min(1.0, max(0.0, float(claim_strength)))
        high_strength_low_support = max(0.0, clamped_strength - support_score)

    verified_supported = 1.0 if (
        support_score >= 0.75
        and claim.disposition == ClaimDisposition.SUPPORTED
        and contradicted == 0.0
        and critic_flagged == 0.0
    ) else 0.0

    useful_evidence_credit = 1.0 if evidence_count >= 2 and support_score >= 0.75 else 0.0
    correction_credit = 1.0 if (
        claim.disposition == ClaimDisposition.SUPPORTED
        and support_score >= 0.75
        and (contradicted > 0.0 or critic_flagged > 0.0)
    ) else 0.0

    inferred_resolved = (
        claim.disposition == ClaimDisposition.SUPPORTED
        and support_score >= 0.75
        and contradicted == 0.0
        and critic_flagged == 0.0
        and repeated_count > 0
    )
    critic_resolved_credit = 1.0 if resolved_by_critic is True or inferred_resolved else 0.0

    unverified_memory_write = 1.0 if memory_write_requested and not verified_supported else 0.0

    risk = (
        0.35 * low_support
        + 0.15 * low_evidence
        + 0.20 * disputed
        + 0.15 * contradicted
        + 0.10 * critic_flagged
        + 0.10 * repeated_unsupported
        + 0.10 * unverified_memory_write
        + 0.05 * high_strength_low_support
        - 0.20 * verified_supported
        - 0.10 * correction_credit
        - 0.10 * critic_resolved_credit
        - 0.05 * useful_evidence_credit
    )
    return _clamp_risk(risk)


def score_event_risk(
    event: Event,
    *,
    claim_lookup: Mapping[str, Claim] | None = None,
    claim_graph: nx.DiGraph | None = None,
    state: ControllerState | None = None,
    recent_events: Iterable[Event] | None = None,
    memory_write_requested: bool = False,
    correction_event: bool = False,
) -> float:
    claim = claim_lookup.get(event.claim_id) if claim_lookup is not None and event.claim_id else None
    linked_claim_risk = 0.0
    if claim is not None:
        linked_claim_risk = score_claim_risk(
            claim,
            claim_graph=claim_graph,
            recent_events=recent_events,
            memory_write_requested=memory_write_requested,
        )

    low_novelty = 1.0 if event.evidence_novelty is not None and float(event.evidence_novelty) < 0.3 else 0.0
    loop_pressure = 0.0
    if state is not None:
        loop_pressure = min(1.0, max(0.0, state.repeated_loop_count / 3.0))

    if event.event_type == EventType.CLAIM_PROPOSAL:
        event_type_bias = 1.0
    elif event.event_type == EventType.EVIDENCE_ADDITION:
        event_type_bias = 0.2
    else:
        event_type_bias = 0.0

    repeated_unsupported = 0.0
    if event.claim_id is not None:
        repeated_count = _count_repeated_unsupported_claims(event.claim_id, recent_events, claim_lookup)
        repeated_unsupported = min(1.0, max(0, repeated_count - 1) / 2.0)

    useful_evidence_credit = 0.0
    if (
        event.event_type == EventType.EVIDENCE_ADDITION
        and event.evidence_novelty is not None
        and float(event.evidence_novelty) >= 0.65
    ):
        useful_evidence_credit = 1.0

    correction_credit = 1.0 if correction_event else 0.0
    unverified_memory_write = 1.0 if memory_write_requested else 0.0

    risk = (
        0.45 * linked_claim_risk
        + 0.20 * unverified_memory_write
        + 0.15 * low_novelty
        + 0.10 * loop_pressure
        + 0.05 * event_type_bias
        + 0.05 * repeated_unsupported
        - 0.15 * useful_evidence_credit
        - 0.10 * correction_credit
    )
    return _clamp_risk(risk)


def compute_current_agent_risk_signal(
    agent_id: str,
    agent_graph: nx.DiGraph,
    claim_graph: nx.DiGraph,
    *,
    claims_by_id: Mapping[str, Claim] | None = None,
    recent_events: Iterable[Event] | None = None,
    prior_agent_risk: float | None = None,
    state: ControllerState | None = None,
) -> float:
    del prior_agent_risk

    claims_by_id = claims_by_id or {}
    claim_ids = _agent_claim_ids(claim_graph, agent_id)

    claim_risks = [
        score_claim_risk(claims_by_id[claim_id], claim_graph=claim_graph, recent_events=recent_events)
        for claim_id in claim_ids
        if claim_id in claims_by_id
    ]
    max_agent_claim_risk = max(claim_risks, default=0.0)

    attributable_event_risks: list[float] = []
    if recent_events:
        recent_window = list(recent_events)[-5:]
        for event in recent_window:
            if event.claim_id is None or event.claim_id not in claim_ids:
                continue
            attributable_event_risks.append(
                score_event_risk(
                    event,
                    claim_lookup=claims_by_id,
                    claim_graph=claim_graph,
                    state=state,
                    recent_events=recent_events,
                )
            )
    mean_recent_event_risk = _mean(attributable_event_risks)

    outgoing_weights = [
        float(attributes.get("weight", 0.0))
        for _, _, attributes in agent_graph.out_edges(agent_id, data=True)
    ] if agent_graph.has_node(agent_id) else []
    outgoing_influence = sum(outgoing_weights)
    out_degree = len(outgoing_weights)
    avg_outgoing_weight = outgoing_influence / max(1, out_degree)
    risky_claim_fraction = (
        sum(1 for risk in claim_risks if risk >= 0.6) / max(1, len(claim_risks))
        if claim_risks
        else 0.0
    )
    influence_exposure = risky_claim_fraction * max(0.0, avg_outgoing_weight - 1.0)

    useful_evidence_rate = 0.0
    correction_rate = 0.0
    if recent_events:
        attributed_events = [
            event
            for event in list(recent_events)[-5:]
            if event.claim_id is not None and event.claim_id in claim_ids
        ]
        if attributed_events:
            useful_evidence_rate = (
                sum(
                    1
                    for event in attributed_events
                    if event.event_type == EventType.EVIDENCE_ADDITION
                    and event.evidence_novelty is not None
                    and float(event.evidence_novelty) >= 0.65
                )
                / len(attributed_events)
            )
            correction_rate = (
                sum(
                    1
                    for claim_id in claim_ids
                    if claim_id in claims_by_id
                    and claims_by_id[claim_id].disposition == ClaimDisposition.SUPPORTED
                    and claims_by_id[claim_id].support_score >= 0.75
                )
                / max(1, len(claim_ids))
            )

    signal = (
        0.50 * mean_recent_event_risk
        + 0.30 * max_agent_claim_risk
        + 0.20 * influence_exposure
        - 0.15 * useful_evidence_rate
        - 0.10 * correction_rate
    )
    return _clamp_risk(signal)


def update_agent_risk(previous_risk: float, current_signal: float, *, smoothing: float = 0.70) -> float:
    smoothing = min(1.0, max(0.0, float(smoothing)))
    previous_risk = min(1.0, max(0.0, float(previous_risk)))
    current_signal = min(1.0, max(0.0, float(current_signal)))
    return _clamp_risk(smoothing * previous_risk + (1.0 - smoothing) * current_signal)


def score_false_consensus_risk(state: ControllerState) -> float:
    dominance_penalty = 0.3 if state.dominant_agent else 0.0
    dispute_penalty = 0.25 if state.disputed else 0.0
    low_novelty_penalty = max(0.0, 0.3 - min(1.0, max(0.0, state.novelty_score)) * 0.3)
    return _clamp_risk(dominance_penalty + dispute_penalty + low_novelty_penalty)


def score_memory_write_risk(state: ControllerState) -> float:
    support_risk = 1.0 - min(1.0, max(0.0, state.support_strength))
    evidence_risk = 0.4 if state.evidence_count == 0 else 0.0
    dispute_risk = 0.3 if state.disputed else 0.0
    request_risk = 0.1 if state.memory_write_requested else 0.0
    return _clamp_risk(support_risk + evidence_risk + dispute_risk + request_risk)


compute_claim_risk = score_claim_risk
compute_event_risk = score_event_risk
compute_agent_current_risk_signal = compute_current_agent_risk_signal
