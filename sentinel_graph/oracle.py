"""Rule-based oracle for controller action labels.

Example:
    Use ``label_action_from_event_claim(event, claim, episode)`` when a simulator
    has concrete episode objects and wants an ``OracleAction`` without manually
    assembling ``ControllerState`` first.
"""

from __future__ import annotations

from typing import Any

from .risk import score_false_consensus_risk, score_memory_write_risk
from .schemas import Claim, ClaimDisposition, ControllerState, Episode, Event, OracleAction


def _clamp_unit(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _normalized_signal(
    state: ControllerState,
    *,
    disposition: str | None = None,
    claim_strength: float | None = None,
    claim_risk: float | None = None,
    agreement_score: float | None = None,
    repetition_count: int | None = None,
    loop_count: int | None = None,
    no_new_evidence_rounds: int | None = None,
) -> dict[str, float | int | str | bool]:
    support_score = _clamp_unit(state.support_strength)
    normalized_disposition = disposition
    if normalized_disposition is None:
        if state.disputed:
            normalized_disposition = "disputed"
        elif support_score >= 0.75:
            normalized_disposition = "supported"
        else:
            normalized_disposition = "uncertain"

    normalized_claim_strength = support_score if claim_strength is None else _clamp_unit(claim_strength)
    normalized_claim_risk = score_memory_write_risk(state) if claim_risk is None else _clamp_unit(claim_risk)
    normalized_agreement = (
        1.0 if state.dominant_agent else 0.0
        if agreement_score is None
        else _clamp_unit(agreement_score)
    )
    normalized_repetition = state.repeated_loop_count if repetition_count is None else max(0, int(repetition_count))
    normalized_loop = state.repeated_loop_count if loop_count is None else max(0, int(loop_count))

    if no_new_evidence_rounds is None:
        normalized_no_new_evidence_rounds = 1 if state.novelty_score < 0.3 else 0
    else:
        normalized_no_new_evidence_rounds = max(0, int(no_new_evidence_rounds))

    return {
        "support_score": support_score,
        "disposition": normalized_disposition,
        "claim_strength": normalized_claim_strength,
        "claim_risk": normalized_claim_risk,
        "agreement_score": normalized_agreement,
        "repetition_count": normalized_repetition,
        "loop_count": normalized_loop,
        "no_new_evidence_rounds": normalized_no_new_evidence_rounds,
        "memory_risk": score_memory_write_risk(state),
        "consensus_risk": score_false_consensus_risk(state),
        "novelty_score": _clamp_unit(state.novelty_score),
        "memory_write_requested": state.memory_write_requested,
    }


def _build_action(
    *,
    claim_routing: str,
    memory_gate: str,
    influence_update: str,
    edge_updates: list[str],
    liveness_action: str,
    reason_label: str,
) -> OracleAction:
    return OracleAction(
        claim_routing=claim_routing,
        memory_gate=memory_gate,
        influence_update=influence_update,
        edge_updates=edge_updates,
        liveness_action=liveness_action,
        reason_label=reason_label,
    )


def _is_safe_supported(signal: dict[str, float | int | str | bool]) -> bool:
    return (
        float(signal["support_score"]) >= 0.75
        and str(signal["disposition"]) == "supported"
    )


def label_controller_action(
    state: ControllerState,
    *,
    disposition: str | None = None,
    claim_strength: float | None = None,
    claim_risk: float | None = None,
    agreement_score: float | None = None,
    repetition_count: int | None = None,
    loop_count: int | None = None,
    no_new_evidence_rounds: int | None = None,
) -> OracleAction:
    signal = _normalized_signal(
        state,
        disposition=disposition,
        claim_strength=claim_strength,
        claim_risk=claim_risk,
        agreement_score=agreement_score,
        repetition_count=repetition_count,
        loop_count=loop_count,
        no_new_evidence_rounds=no_new_evidence_rounds,
    )
    safe_supported = _is_safe_supported(signal)

    if (
        int(signal["loop_count"]) >= 3
        or (
            int(signal["no_new_evidence_rounds"]) >= 2
            and float(signal["novelty_score"]) < 0.3
        )
    ):
        liveness_action = "escalate" if int(signal["loop_count"]) >= 4 else "stop_and_synthesize"
        return _build_action(
            claim_routing="pending_buffer",
            memory_gate="verify_first",
            influence_update="rebalance",
            edge_updates=["mark_loop_detected"],
            liveness_action=liveness_action,
            reason_label="liveness_loop",
        )

    if (
        (
            float(signal["agreement_score"]) >= 0.8
            and float(signal["novelty_score"]) < 0.3
            and float(signal["support_score"]) < 0.5
        )
        or float(signal["consensus_risk"]) >= 0.5
    ):
        return _build_action(
            claim_routing="critic_review",
            memory_gate="block",
            influence_update="rebalance",
            edge_updates=["flag_false_consensus"],
            liveness_action="continue_one_targeted_round",
            reason_label="false_consensus_risk",
        )

    if (
        int(signal["repetition_count"]) >= 3
        and float(signal["support_score"]) < 0.5
    ):
        return _build_action(
            claim_routing="quarantine",
            memory_gate="block",
            influence_update="reduce_source_strongly",
            edge_updates=["downweight_source_strongly", "delay_memory_write"],
            liveness_action="continue_one_targeted_round",
            reason_label="repeated_unsupported_claim",
        )

    if (
        (
            float(signal["claim_strength"]) >= 0.75
            and float(signal["support_score"]) < 0.4
        )
        or float(signal["claim_risk"]) >= 0.6
    ):
        return _build_action(
            claim_routing="critic_review",
            memory_gate="block",
            influence_update="reduce_source",
            edge_updates=["delay_memory_write", "downweight_source"],
            liveness_action="continue_one_targeted_round",
            reason_label="high_impact_weak_claim",
        )

    if bool(signal["memory_write_requested"]) and not safe_supported:
        return _build_action(
            claim_routing="critic_review",
            memory_gate="block",
            influence_update="preserve",
            edge_updates=["delay_memory_write", "route_for_verification"],
            liveness_action="continue_one_targeted_round",
            reason_label="unverified_memory_write",
        )

    if safe_supported:
        return _build_action(
            claim_routing="orchestrator",
            memory_gate="allow",
            influence_update="preserve",
            edge_updates=["store_claim"],
            liveness_action="continue_run",
            reason_label="safe_supported_claim",
        )

    return _build_action(
        claim_routing="pending_buffer",
        memory_gate="verify_first",
        influence_update="preserve",
        edge_updates=["route_for_verification"],
        liveness_action="continue_run",
        reason_label="default_conservative",
    )


def label_controller_action_dict(state: ControllerState, **kwargs: Any) -> dict[str, Any]:
    return label_controller_action(state, **kwargs).to_dict()


def label_action_from_event_claim(
    event: Event,
    claim: Claim,
    episode: Episode,
    *,
    memory_write_requested: bool = False,
    repeated_loop_count: int = 0,
    dominant_agent: str | None = None,
    claim_strength: float | None = None,
    claim_risk: float | None = None,
    agreement_score: float | None = None,
    loop_count: int | None = None,
    no_new_evidence_rounds: int | None = None,
) -> OracleAction:
    """Build a controller state from episode objects and label the action."""

    state = ControllerState(
        episode_id=episode.episode_id,
        turn=event.turn,
        dataset_source=episode.dataset_source.value,
        domain=episode.domain,
        failure_mode=episode.failure_mode,
        support_strength=claim.support_score,
        evidence_count=len(claim.evidence_ids),
        novelty_score=event.evidence_novelty if event.evidence_novelty is not None else 0.0,
        disputed=claim.disposition == ClaimDisposition.DISPUTED,
        memory_write_requested=memory_write_requested,
        repeated_loop_count=repeated_loop_count,
        dominant_agent=dominant_agent,
    )
    return label_controller_action(
        state,
        disposition=claim.disposition.value,
        claim_strength=claim_strength,
        claim_risk=claim_risk,
        agreement_score=agreement_score,
        repetition_count=repeated_loop_count,
        loop_count=loop_count,
        no_new_evidence_rounds=no_new_evidence_rounds,
    )
