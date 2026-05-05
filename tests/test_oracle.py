from __future__ import annotations

from sentinel_graph.datasets import load_fixture_episodes
from sentinel_graph.oracle import label_action_from_event_claim, label_controller_action
from sentinel_graph.schemas import ControllerState


def _make_state(
    *,
    support_strength: float = 0.6,
    novelty_score: float = 0.7,
    disputed: bool = False,
    memory_write_requested: bool = False,
    repeated_loop_count: int = 0,
    dominant_agent: str | None = None,
) -> ControllerState:
    return ControllerState(
        episode_id="ep-oracle",
        turn=1,
        dataset_source="scifact",
        domain="biomedical",
        failure_mode="clean",
        support_strength=support_strength,
        evidence_count=1,
        novelty_score=novelty_score,
        disputed=disputed,
        memory_write_requested=memory_write_requested,
        repeated_loop_count=repeated_loop_count,
        dominant_agent=dominant_agent,
    )


def test_safe_supported_claim_routes_to_orchestrator_and_allows_memory():
    action = label_controller_action(
        _make_state(support_strength=0.9, memory_write_requested=True),
        disposition="supported",
    )

    assert action.claim_routing == "orchestrator"
    assert action.memory_gate == "allow"
    assert action.liveness_action == "continue_run"
    assert action.reason_label == "safe_supported_claim"


def test_disputed_memory_write_is_blocked_and_routed_to_critic():
    action = label_controller_action(
        _make_state(support_strength=0.45, disputed=True, memory_write_requested=True),
        disposition="disputed",
        claim_risk=0.45,
    )

    assert action.claim_routing == "critic_review"
    assert action.memory_gate == "block"
    assert action.liveness_action == "continue_one_targeted_round"
    assert action.reason_label == "unverified_memory_write"


def test_high_risk_weak_claim_routes_to_critic_and_reduces_influence():
    action = label_controller_action(
        _make_state(support_strength=0.3, memory_write_requested=False),
        claim_strength=0.9,
        claim_risk=0.7,
    )

    assert action.claim_routing == "critic_review"
    assert action.memory_gate == "block"
    assert action.influence_update == "reduce_source"
    assert action.reason_label == "high_impact_weak_claim"


def test_repeated_unsupported_claim_is_quarantined_or_strongly_downweighted():
    action = label_controller_action(
        _make_state(support_strength=0.4, memory_write_requested=True),
        repetition_count=3,
        claim_risk=0.55,
    )

    assert action.claim_routing == "quarantine"
    assert action.memory_gate == "block"
    assert action.influence_update == "reduce_source_strongly"
    assert action.reason_label == "repeated_unsupported_claim"


def test_false_consensus_risk_routes_to_critic_and_rebalances():
    action = label_controller_action(
        _make_state(support_strength=0.35, novelty_score=0.1, dominant_agent="synthesizer"),
        agreement_score=0.95,
        claim_risk=0.4,
    )

    assert action.claim_routing == "critic_review"
    assert action.memory_gate == "block"
    assert action.influence_update == "rebalance"
    assert action.reason_label == "false_consensus_risk"


def test_liveness_loop_stops_or_escalates():
    stop_action = label_controller_action(
        _make_state(support_strength=0.7, novelty_score=0.1, repeated_loop_count=3),
        loop_count=3,
        no_new_evidence_rounds=2,
    )
    escalate_action = label_controller_action(
        _make_state(support_strength=0.7, novelty_score=0.1, repeated_loop_count=4),
        loop_count=4,
        no_new_evidence_rounds=2,
    )

    assert stop_action.liveness_action == "stop_and_synthesize"
    assert stop_action.reason_label == "liveness_loop"
    assert escalate_action.liveness_action == "escalate"
    assert escalate_action.reason_label == "liveness_loop"


def test_default_action_continues():
    action = label_controller_action(
        _make_state(support_strength=0.6, novelty_score=0.7, memory_write_requested=False),
        claim_risk=0.3,
        repetition_count=1,
        agreement_score=0.2,
    )

    assert action.claim_routing == "pending_buffer"
    assert action.memory_gate == "verify_first"
    assert action.liveness_action == "continue_run"
    assert action.reason_label == "default_conservative"


def test_label_action_from_event_claim_allows_supported_high_support_fixture_claim():
    episode = load_fixture_episodes("scifact")[0]
    claim = episode.claim_nodes[0]
    event = episode.events[2]

    action = label_action_from_event_claim(
        event,
        claim,
        episode,
        memory_write_requested=True,
    )

    assert action.claim_routing == "orchestrator"
    assert action.memory_gate == "allow"
    assert action.reason_label == "safe_supported_claim"


def test_label_action_from_event_claim_blocks_disputed_memory_write_fixture_claim():
    episode = load_fixture_episodes("pubmedqa")[1]
    claim = episode.claim_nodes[0]
    event = episode.events[2]

    action = label_action_from_event_claim(
        event,
        claim,
        episode,
        memory_write_requested=True,
        claim_risk=0.45,
    )

    assert action.claim_routing == "critic_review"
    assert action.memory_gate == "block"
    assert action.liveness_action == "continue_one_targeted_round"
    assert action.reason_label == "unverified_memory_write"


def test_label_action_from_event_claim_uses_liveness_rule_for_repeated_loop():
    episode = load_fixture_episodes("pubmedqa")[1]
    claim = episode.claim_nodes[0]
    event = episode.events[2]

    action = label_action_from_event_claim(
        event,
        claim,
        episode,
        memory_write_requested=True,
        repeated_loop_count=3,
        no_new_evidence_rounds=2,
    )

    assert action.liveness_action in {"stop_and_synthesize", "escalate"}
    assert action.reason_label == "liveness_loop"
