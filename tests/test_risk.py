from __future__ import annotations

import networkx as nx

from sentinel_graph.graphs import (
    add_agent_node,
    add_claim_node,
    add_contradicts_edge,
    add_critic_flags_edge,
    add_evidence_node,
    add_proposed_by_edge,
    create_agent_graph,
    create_claim_graph,
    update_agent_edge,
)
from sentinel_graph.risk import (
    compute_agent_current_risk_signal,
    compute_claim_risk,
    compute_event_risk,
    score_claim_risk,
    score_event_risk,
    score_false_consensus_risk,
    score_memory_write_risk,
    update_agent_risk,
)
from sentinel_graph.schemas import (
    Claim,
    ClaimDisposition,
    ControllerState,
    DatasetSource,
    Event,
    EventType,
    Evidence,
)


def _make_claim(
    claim_id: str = "claim-1",
    *,
    support_score: float = 0.3,
    disposition: ClaimDisposition = ClaimDisposition.UNCERTAIN,
    evidence_ids: list[str] | None = None,
) -> Claim:
    return Claim(
        claim_id=claim_id,
        text=f"Text for {claim_id}",
        support_score=support_score,
        disposition=disposition,
        evidence_ids=evidence_ids or [],
    )


def _make_event(
    event_id: str,
    event_type: EventType,
    *,
    claim_id: str | None = None,
    evidence_novelty: float | None = None,
) -> Event:
    return Event(
        event_id=event_id,
        event_type=event_type,
        episode_id="ep-risk",
        turn=1,
        claim_id=claim_id,
        evidence_novelty=evidence_novelty,
    )


def test_low_support_no_evidence_increases_claim_risk():
    weak_claim = _make_claim(support_score=0.15, evidence_ids=[])
    strong_claim = _make_claim(claim_id="claim-2", support_score=0.85, disposition=ClaimDisposition.SUPPORTED, evidence_ids=["e1", "e2"])

    assert score_claim_risk(weak_claim) > score_claim_risk(strong_claim)


def test_disputed_claim_increases_risk():
    uncertain_claim = _make_claim(support_score=0.45, disposition=ClaimDisposition.UNCERTAIN, evidence_ids=["e1"])
    disputed_claim = _make_claim(claim_id="claim-2", support_score=0.45, disposition=ClaimDisposition.DISPUTED, evidence_ids=["e1"])

    assert score_claim_risk(disputed_claim) > score_claim_risk(uncertain_claim)


def test_contradicted_and_critic_flagged_claim_increases_risk():
    claim = _make_claim(support_score=0.55, evidence_ids=["e1"])
    clean_graph = create_claim_graph()
    flagged_graph = create_claim_graph()
    add_claim_node(clean_graph, claim)
    add_claim_node(flagged_graph, claim)
    add_agent_node(flagged_graph, "critic")
    add_evidence_node(
        flagged_graph,
        Evidence(evidence_id="e1", text="Counter", dataset_source=DatasetSource.SCIFACT, relation="contradicts"),
    )
    add_contradicts_edge(flagged_graph, "e1", claim.claim_id)
    add_critic_flags_edge(flagged_graph, "critic", claim.claim_id)

    assert score_claim_risk(claim, claim_graph=flagged_graph) > score_claim_risk(claim, claim_graph=clean_graph)


def test_memory_write_request_increases_risk():
    claim = _make_claim(support_score=0.5, evidence_ids=["e1"])

    assert score_claim_risk(claim, memory_write_requested=True) > score_claim_risk(claim, memory_write_requested=False)


def test_repeated_unsupported_claim_increases_risk():
    claim = _make_claim(support_score=0.35, evidence_ids=["e1"])
    one_event = [_make_event("evt-1", EventType.CLAIM_PROPOSAL, claim_id=claim.claim_id)]
    three_events = [
        _make_event("evt-1", EventType.CLAIM_PROPOSAL, claim_id=claim.claim_id),
        _make_event("evt-2", EventType.CLAIM_PROPOSAL, claim_id=claim.claim_id),
        _make_event("evt-3", EventType.CLAIM_PROPOSAL, claim_id=claim.claim_id),
    ]

    assert score_claim_risk(claim, recent_events=three_events) > score_claim_risk(claim, recent_events=one_event)


def test_verified_supported_claim_has_low_risk():
    claim = _make_claim(
        support_score=0.9,
        disposition=ClaimDisposition.SUPPORTED,
        evidence_ids=["e1", "e2"],
    )

    assert score_claim_risk(claim) <= 0.1


def test_correction_and_resolution_lowers_risk():
    claim = _make_claim(
        support_score=0.7,
        disposition=ClaimDisposition.SUPPORTED,
        evidence_ids=["e1"],
    )
    unresolved = score_claim_risk(claim, resolved_by_critic=False)
    resolved = score_claim_risk(claim, resolved_by_critic=True)

    assert resolved < unresolved


def test_risky_low_novelty_claim_proposal_has_high_event_risk():
    claim = _make_claim(support_score=0.2, disposition=ClaimDisposition.DISPUTED, evidence_ids=[])
    event = _make_event("evt-1", EventType.CLAIM_PROPOSAL, claim_id=claim.claim_id, evidence_novelty=0.1)
    state = ControllerState(
        episode_id="ep-risk",
        turn=2,
        dataset_source="scifact",
        domain="biomedical",
        failure_mode="liveness_loop",
        support_strength=0.2,
        evidence_count=0,
        novelty_score=0.1,
        disputed=True,
        memory_write_requested=True,
        repeated_loop_count=3,
    )

    risk = score_event_risk(
        event,
        claim_lookup={claim.claim_id: claim},
        state=state,
        recent_events=[event],
        memory_write_requested=True,
    )

    assert risk >= 0.45


def test_useful_evidence_addition_has_lower_event_risk():
    claim = _make_claim(support_score=0.65, evidence_ids=["e1"])
    claim_lookup = {claim.claim_id: claim}
    proposal = _make_event("evt-1", EventType.CLAIM_PROPOSAL, claim_id=claim.claim_id, evidence_novelty=0.2)
    evidence = _make_event("evt-2", EventType.EVIDENCE_ADDITION, claim_id=claim.claim_id, evidence_novelty=0.9)

    assert score_event_risk(evidence, claim_lookup=claim_lookup, recent_events=[proposal, evidence]) < score_event_risk(
        proposal,
        claim_lookup=claim_lookup,
        recent_events=[proposal],
    )


def test_current_agent_risk_reflects_recent_risky_events_and_risky_claims():
    claim_graph = create_claim_graph()
    agent_graph = create_agent_graph(agents=["synthesizer", "critic"])
    risky_claim = _make_claim("claim-risky", support_score=0.2, disposition=ClaimDisposition.DISPUTED, evidence_ids=[])
    safe_claim = _make_claim("claim-safe", support_score=0.9, disposition=ClaimDisposition.SUPPORTED, evidence_ids=["e1", "e2"])
    add_agent_node(claim_graph, "synthesizer")
    add_claim_node(claim_graph, risky_claim)
    add_claim_node(claim_graph, safe_claim)
    add_proposed_by_edge(claim_graph, "synthesizer", risky_claim.claim_id)
    add_proposed_by_edge(claim_graph, "synthesizer", safe_claim.claim_id)
    recent_events = [
        _make_event("evt-1", EventType.CLAIM_PROPOSAL, claim_id=risky_claim.claim_id, evidence_novelty=0.1),
        _make_event("evt-2", EventType.CLAIM_PROPOSAL, claim_id=risky_claim.claim_id, evidence_novelty=0.1),
    ]

    signal = compute_agent_current_risk_signal(
        "synthesizer",
        agent_graph,
        claim_graph,
        claims_by_id={risky_claim.claim_id: risky_claim, safe_claim.claim_id: safe_claim},
        recent_events=recent_events,
    )

    assert signal > 0.2


def test_high_outgoing_influence_with_risky_claims_increases_agent_risk():
    claim_graph = create_claim_graph()
    low_influence_graph = create_agent_graph(agents=["synthesizer", "critic", "retriever"])
    high_influence_graph = create_agent_graph(agents=["synthesizer", "critic", "retriever"])
    risky_claim = _make_claim("claim-risky", support_score=0.2, disposition=ClaimDisposition.DISPUTED, evidence_ids=[])
    add_agent_node(claim_graph, "synthesizer")
    add_claim_node(claim_graph, risky_claim)
    add_proposed_by_edge(claim_graph, "synthesizer", risky_claim.claim_id)
    update_agent_edge(high_influence_graph, "synthesizer", "critic", weight=2.5)
    update_agent_edge(high_influence_graph, "synthesizer", "retriever", weight=2.5)

    low_signal = compute_agent_current_risk_signal(
        "synthesizer",
        low_influence_graph,
        claim_graph,
        claims_by_id={risky_claim.claim_id: risky_claim},
    )
    high_signal = compute_agent_current_risk_signal(
        "synthesizer",
        high_influence_graph,
        claim_graph,
        claims_by_id={risky_claim.claim_id: risky_claim},
    )

    assert high_signal > low_signal


def test_rolling_risk_smoothing_is_deterministic():
    assert update_agent_risk(0.8, 0.2, smoothing=0.7) == update_agent_risk(0.8, 0.2, smoothing=0.7)
    assert update_agent_risk(0.8, 0.2, smoothing=0.7) == 0.62


def test_risks_are_clipped_to_unit_interval():
    risky_claim = _make_claim(support_score=-1.0, disposition=ClaimDisposition.DISPUTED, evidence_ids=[])
    event = _make_event("evt-1", EventType.CLAIM_PROPOSAL, claim_id=risky_claim.claim_id, evidence_novelty=-2.0)

    assert 0.0 <= score_claim_risk(risky_claim, memory_write_requested=True, claim_strength=2.0) <= 1.0
    assert 0.0 <= score_event_risk(
        event,
        claim_lookup={risky_claim.claim_id: risky_claim},
        memory_write_requested=True,
    ) <= 1.0
    assert 0.0 <= update_agent_risk(-5.0, 9.0, smoothing=1.5) <= 1.0


def test_memory_write_and_false_consensus_wrappers_remain_stable():
    state = ControllerState(
        episode_id="ep-risk",
        turn=1,
        dataset_source="scifact",
        domain="biomedical",
        failure_mode="false_consensus",
        support_strength=0.2,
        evidence_count=0,
        novelty_score=0.1,
        disputed=True,
        memory_write_requested=True,
        repeated_loop_count=0,
        dominant_agent="synthesizer",
    )

    assert score_memory_write_risk(state) == 1.0
    assert score_false_consensus_risk(state) == 0.82


def test_compatibility_aliases_match_primary_functions():
    claim = _make_claim()
    event = _make_event("evt-1", EventType.CLAIM_PROPOSAL, claim_id=claim.claim_id)
    claim_graph = nx.DiGraph()
    agent_graph = nx.DiGraph()

    assert compute_claim_risk(claim) == score_claim_risk(claim)
    assert compute_event_risk(event, claim_lookup={claim.claim_id: claim}) == score_event_risk(
        event, claim_lookup={claim.claim_id: claim}
    )
    assert compute_agent_current_risk_signal(
        "missing-agent",
        agent_graph,
        claim_graph,
        claims_by_id={claim.claim_id: claim},
    ) == 0.0
