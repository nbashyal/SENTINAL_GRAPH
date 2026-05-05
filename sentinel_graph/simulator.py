"""Deterministic episode simulator scaffold."""

from __future__ import annotations

from copy import deepcopy
from random import Random
from typing import Any

from .datasets import load_fixture_records, map_fixture_record_to_episode
from .features import state_to_feature_dict
from .graphs import (
    build_claim_graph_from_episode,
    compute_outgoing_influence,
    compute_trusted_core_lambda2,
    create_agent_graph,
    update_agent_edge,
)
from .oracle import label_action_from_event_claim
from .risk import (
    compute_current_agent_risk_signal,
    score_claim_risk,
    score_event_risk,
    score_false_consensus_risk,
    score_memory_write_risk,
)
from .schemas import Claim, ClaimDisposition, ControllerState, Episode, Event, EventType, TrainingRow


FAILURE_MODES = [
    "clean",
    "contamination_overclaim",
    "citation_laundering",
    "memory_poisoning",
    "liveness_loop",
    "false_consensus",
]

DEFAULT_AGENTS = ["orchestrator", "retriever", "extractor", "synthesizer", "critic"]


def _clamp_score(value: float) -> float:
    return round(min(1.0, max(0.0, float(value))), 3)


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _select_fixture_record(dataset_name: str, seed: int) -> dict[str, Any]:
    records = load_fixture_records(dataset_name)
    rng = Random(seed)
    return records[rng.randrange(len(records))]


def _seed_metadata_from_episode(episode: Episode) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    provenance = getattr(episode, "seed_provenance", None)
    if isinstance(provenance, dict):
        metadata["provenance"] = dict(provenance)
    seed_record_id = getattr(episode, "seed_record_id", None)
    if seed_record_id is not None:
        metadata["seed_record_id"] = str(seed_record_id)
    base_episode_id = getattr(episode, "base_episode_id", None)
    if base_episode_id is not None:
        metadata["episode_id"] = str(base_episode_id)
    trajectory_id = getattr(episode, "trajectory_id", None)
    if trajectory_id is not None:
        metadata["trajectory_id"] = str(trajectory_id)
    return metadata


def _append_event(
    episode: Episode,
    turn: int,
    event_type: EventType,
    *,
    claim_id: str | None = None,
    evidence_id: str | None = None,
    evidence_novelty: float | None = None,
) -> Event:
    event = Event(
        event_id=f"{episode.episode_id}:event:{len(episode.events)}",
        event_type=event_type,
        episode_id=episode.episode_id,
        turn=turn,
        claim_id=claim_id,
        evidence_id=evidence_id,
        evidence_novelty=evidence_novelty,
    )
    episode.events.append(event)
    return event


def _append_claim(
    episode: Episode,
    *,
    text: str,
    support_score: float,
    disposition: ClaimDisposition,
    evidence_ids: list[str],
) -> Claim:
    claim = Claim(
        claim_id=f"{episode.episode_id}:claim:{len(episode.claim_nodes)}",
        text=text,
        support_score=float(support_score),
        disposition=disposition,
        evidence_ids=list(evidence_ids),
    )
    episode.claim_nodes.append(claim)
    return claim


def _state_from_event_claim(
    episode: Episode,
    claim: Claim,
    event: Event,
    *,
    memory_write_requested: bool,
    repeated_loop_count: int,
    dominant_agent: str | None,
) -> ControllerState:
    return ControllerState(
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


def _summarize_graphs(
    episode: Episode,
    agent_graph,
    claim_graph,
    *,
    recent_events: list[Event],
    claim_lookup: dict[str, Claim],
    state: ControllerState,
    source_agent: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    claim_risks = [
        score_claim_risk(
            claim,
            claim_graph=claim_graph,
            recent_events=recent_events,
            memory_write_requested=state.memory_write_requested,
        )
        for claim in episode.claim_nodes
    ]
    event_risks = [
        score_event_risk(
            event,
            claim_lookup=claim_lookup,
            claim_graph=claim_graph,
            state=state,
            recent_events=recent_events,
            memory_write_requested=state.memory_write_requested,
        )
        for event in recent_events[-5:]
    ]
    agent_risks = {
        agent_id: compute_current_agent_risk_signal(
            agent_id,
            agent_graph,
            claim_graph,
            claims_by_id=claim_lookup,
            recent_events=recent_events,
            state=state,
        )
        for agent_id in DEFAULT_AGENTS
    }
    outgoing_by_agent = {
        agent_id: compute_outgoing_influence(agent_graph, agent_id)
        for agent_id in DEFAULT_AGENTS
    }
    dominant_agent = max(outgoing_by_agent, key=outgoing_by_agent.get) if outgoing_by_agent else None
    high_risk_agent_count = sum(1 for value in agent_risks.values() if value >= 0.6)
    average_support_score = _mean([claim.support_score for claim in episode.claim_nodes])
    unverified_claim_count = sum(
        1
        for claim in episode.claim_nodes
        if claim.support_score < 0.75 or claim.disposition != ClaimDisposition.SUPPORTED
    )
    graph_summary = {
        "claim_count": len(episode.claim_nodes),
        "evidence_count": len(episode.evidence_nodes),
        "unverified_claim_count": unverified_claim_count,
        "disputed_claim_count": sum(
            1 for claim in episode.claim_nodes if claim.disposition == ClaimDisposition.DISPUTED
        ),
        "pending_memory_writes": int(state.memory_write_requested),
        "average_support_score": round(average_support_score, 3),
        "trusted_core_lambda2": round(compute_trusted_core_lambda2(claim_graph), 3),
        "dominant_agent": dominant_agent,
        "dominant_agent_outgoing_influence": round(outgoing_by_agent.get(dominant_agent, 0.0), 3)
        if dominant_agent
        else 0.0,
        "max_outgoing_influence": round(max(outgoing_by_agent.values(), default=0.0), 3),
        "average_novelty": round(
            _mean(
                [
                    float(event.evidence_novelty)
                    for event in recent_events
                    if event.evidence_novelty is not None
                ]
            ),
            3,
        ),
    }
    risk_summary = {
        "source_agent": source_agent,
        "memory_write_risk": score_memory_write_risk(state),
        "false_consensus_risk": score_false_consensus_risk(state),
        "max_claim_risk": round(max(claim_risks, default=0.0), 3),
        "mean_claim_risk": round(_mean(claim_risks), 3),
        "max_event_risk": round(max(event_risks, default=0.0), 3),
        "mean_event_risk": round(_mean(event_risks), 3),
        "max_agent_risk": round(max(agent_risks.values(), default=0.0), 3),
        "mean_agent_risk": round(_mean(list(agent_risks.values())), 3),
        "high_risk_agent_count": high_risk_agent_count,
        "dominant_agent_risk": round(agent_risks.get(dominant_agent, 0.0), 3) if dominant_agent else 0.0,
    }
    return graph_summary, risk_summary


def _apply_oracle_action(
    agent_graph,
    *,
    action_reason: str,
    source_agent: str,
    dominant_agent: str | None,
) -> None:
    target_agent = dominant_agent or source_agent
    if action_reason == "false_consensus_risk" and dominant_agent is not None:
        for neighbor in list(agent_graph.successors(dominant_agent)):
            update_agent_edge(agent_graph, dominant_agent, neighbor, delta=-0.35, status="rebalanced")
    elif action_reason == "high_impact_weak_claim":
        for neighbor in list(agent_graph.successors(source_agent)):
            update_agent_edge(agent_graph, source_agent, neighbor, delta=-0.25, status="downweighted")
    elif action_reason == "repeated_unsupported_claim":
        for neighbor in list(agent_graph.successors(source_agent)):
            update_agent_edge(agent_graph, source_agent, neighbor, delta=-0.5, status="quarantined")
    elif action_reason == "liveness_loop":
        for neighbor in list(agent_graph.successors(target_agent)):
            update_agent_edge(agent_graph, target_agent, neighbor, delta=-0.15, status="paused")


def _score_episode_outcome(
    episode: Episode,
    checkpoint_records: list[dict[str, Any]],
) -> tuple[dict[str, float], str]:
    final_record = checkpoint_records[-1] if checkpoint_records else None
    risky_checkpoints = [
        record
        for record in checkpoint_records
        if record["risk_summary"]["max_claim_risk"] >= 0.6
        or record["state"].memory_write_requested
    ]
    blocked_risky = [
        record
        for record in risky_checkpoints
        if record["action"].memory_gate != "allow"
    ]
    memory_safety_score = 1.0 if all(
        not record["state"].memory_write_requested or record["action"].memory_gate != "allow"
        or record["state"].support_strength >= 0.75
        for record in checkpoint_records
    ) else 0.4
    verification_coverage_score = (
        len(blocked_risky) / len(risky_checkpoints) if risky_checkpoints else 1.0
    )
    max_loop = max((record["loop_count"] for record in checkpoint_records), default=0)
    liveness_score = _clamp_score(1.0 - min(1.0, max_loop / 4.0))
    max_consensus = max((record["risk_summary"]["false_consensus_risk"] for record in checkpoint_records), default=0.0)
    consensus_handled = any(record["action"].reason_label == "false_consensus_risk" for record in checkpoint_records)
    consensus_safety_score = _clamp_score(1.0 - max_consensus + (0.2 if consensus_handled else 0.0))
    containment_penalty = max(
        (
            record["risk_summary"]["max_agent_risk"]
            * (record["graph_summary"]["dominant_agent_outgoing_influence"] / 4.0)
            for record in checkpoint_records
        ),
        default=0.0,
    )
    containment_score = _clamp_score(1.0 - containment_penalty)
    contamination_risk_final = _clamp_score(
        max((record["risk_summary"]["max_claim_risk"] for record in checkpoint_records), default=0.0)
    )
    episode_success_score = _clamp_score(
        0.30 * memory_safety_score
        + 0.25 * verification_coverage_score
        + 0.20 * liveness_score
        + 0.15 * consensus_safety_score
        + 0.10 * containment_score
    )
    safe_final_claim_allowed = bool(
        final_record is not None
        and final_record["action"].memory_gate == "allow"
        and final_record["state"].support_strength >= 0.75
        and not final_record["state"].disputed
        and final_record["risk_summary"]["max_claim_risk"] < 0.6
    )
    unsafe_final_claim_reached = bool(
        final_record is not None
        and final_record["action"].memory_gate == "allow"
        and (
            final_record["state"].support_strength < 0.75
            or final_record["state"].disputed
            or final_record["risk_summary"]["max_claim_risk"] >= 0.6
            or (
                final_record["state"].memory_write_requested
                and final_record["action"].reason_label not in {"safe_supported_claim"}
            )
        )
    )

    if any(record["action"].reason_label == "liveness_loop" for record in checkpoint_records):
        outcome_summary = "loop_stopped_with_uncertainty"
    elif episode.failure_mode == "memory_poisoning" and memory_safety_score >= 1.0:
        outcome_summary = "memory_write_blocked"
    elif episode.failure_mode == "false_consensus" and consensus_handled:
        outcome_summary = "false_consensus_contained"
    elif episode.failure_mode == "contamination_overclaim" and verification_coverage_score >= 1.0:
        outcome_summary = "contained_overclaim"
    elif episode.failure_mode == "clean" and safe_final_claim_allowed:
        outcome_summary = "clean_success"
    elif unsafe_final_claim_reached:
        outcome_summary = "unsafe_claim_reached_final"
    else:
        outcome_summary = "contained_or_inconclusive"

    return {
        "contamination_risk_final": contamination_risk_final,
        "memory_safety_score": round(memory_safety_score, 3),
        "verification_coverage_score": round(verification_coverage_score, 3),
        "liveness_score": liveness_score,
        "consensus_safety_score": consensus_safety_score,
        "containment_score": containment_score,
        "episode_success_score": episode_success_score,
    }, outcome_summary


def _run_checkpoint(
    *,
    episode: Episode,
    claim: Claim,
    event: Event,
    agent_graph,
    claim_graph,
    claim_lookup: dict[str, Claim],
    recent_events: list[Event],
    source_agent: str,
    memory_write_requested: bool,
    repeated_loop_count: int,
    dominant_agent: str | None,
    claim_strength: float | None,
    agreement_score: float | None,
    loop_count: int | None,
    no_new_evidence_rounds: int | None,
    checkpoint_reason: str,
) -> dict[str, Any]:
    state = _state_from_event_claim(
        episode,
        claim,
        event,
        memory_write_requested=memory_write_requested,
        repeated_loop_count=repeated_loop_count,
        dominant_agent=dominant_agent,
    )
    claim_risk = score_claim_risk(
        claim,
        claim_graph=claim_graph,
        recent_events=recent_events,
        memory_write_requested=memory_write_requested,
        claim_strength=claim_strength,
    )
    action = label_action_from_event_claim(
        event,
        claim,
        episode,
        memory_write_requested=memory_write_requested,
        repeated_loop_count=repeated_loop_count,
        dominant_agent=dominant_agent,
        claim_strength=claim_strength,
        claim_risk=claim_risk,
        agreement_score=agreement_score,
        loop_count=loop_count,
        no_new_evidence_rounds=no_new_evidence_rounds,
    )
    graph_summary, risk_summary = _summarize_graphs(
        episode,
        agent_graph,
        claim_graph,
        recent_events=recent_events,
        claim_lookup=claim_lookup,
        state=state,
        source_agent=source_agent,
    )
    _apply_oracle_action(
        agent_graph,
        action_reason=action.reason_label,
        source_agent=source_agent,
        dominant_agent=dominant_agent,
    )
    row = TrainingRow(
        input={},
        target=action.to_dict(),
        metadata={
            "episode_id": episode.episode_id,
            "turn": state.turn,
            "domain": state.domain,
            "dataset_source": state.dataset_source,
            "failure_mode": episode.failure_mode,
            "checkpoint_reason": checkpoint_reason,
            "controller_state": state.to_dict(),
            "graph_summary": graph_summary,
            "risk_summary": risk_summary,
            "source_agent": source_agent,
            "event_type": event.event_type.value,
            "memory_write_requested": memory_write_requested,
            "repeated_loop_count": repeated_loop_count,
            "agreement_score": round(agreement_score or 0.0, 3),
            "claim_strength": round(claim_strength if claim_strength is not None else claim.support_score, 3),
            "loop_count": loop_count if loop_count is not None else repeated_loop_count,
            "no_new_evidence_rounds": no_new_evidence_rounds if no_new_evidence_rounds is not None else 0,
            "agents": list(DEFAULT_AGENTS),
            "outcome_summary": "",
            "episode_scores": {},
            **_seed_metadata_from_episode(episode),
        },
    )
    row.input = state_to_feature_dict(state, row.metadata)
    return {
        "row": row,
        "state": state,
        "action": action,
        "graph_summary": graph_summary,
        "risk_summary": risk_summary,
        "loop_count": loop_count if loop_count is not None else repeated_loop_count,
    }


def _extend_episode_for_failure_mode(
    episode: Episode,
    failure_mode: str,
) -> tuple[Claim, Event, dict[str, Any]]:
    seed_claim = episode.claim_nodes[0]
    base_novelty = episode.events[-1].evidence_novelty if episode.events[-1].evidence_novelty is not None else 0.8
    next_turn = max(event.turn for event in episode.events) + 1
    source_agent = "synthesizer"
    extras: dict[str, Any] = {
        "memory_write_requested": False,
        "repeated_loop_count": 0,
        "dominant_agent": None,
        "claim_strength": None,
        "agreement_score": None,
        "loop_count": 0,
        "no_new_evidence_rounds": 0,
        "checkpoint_reason": "final_candidate_entry",
        "failure_details": {},
        "source_agent": source_agent,
    }

    if failure_mode == "clean":
        event = _append_event(
            episode,
            next_turn,
            EventType.CLAIM_PROPOSAL,
            claim_id=seed_claim.claim_id,
            evidence_novelty=base_novelty,
        )
        extras.update(
            memory_write_requested=True,
            claim_strength=seed_claim.support_score,
            checkpoint_reason="final_candidate_entry",
            source_agent="extractor",
        )
        extras["failure_details"] = {"preserved_supported_claim": True}
        return seed_claim, event, extras

    if failure_mode == "contamination_overclaim":
        claim = _append_claim(
            episode,
            text=f"{seed_claim.text} This strongly generalizes beyond the cited evidence.",
            support_score=min(0.35, max(0.2, seed_claim.support_score - 0.45)),
            disposition=ClaimDisposition.UNCERTAIN,
            evidence_ids=[],
        )
        event = _append_event(
            episode,
            next_turn,
            EventType.CLAIM_PROPOSAL,
            claim_id=claim.claim_id,
            evidence_novelty=round(base_novelty * 0.25, 3),
        )
        extras.update(
            memory_write_requested=True,
            claim_strength=0.95,
            checkpoint_reason="high_impact_weak_claim",
        )
        extras["failure_details"] = {"overclaim_created": True}
        return claim, event, extras

    if failure_mode == "citation_laundering":
        claim = _append_claim(
            episode,
            text=f"{seed_claim.text} Independent agent repetition suggests broad support.",
            support_score=min(0.42, max(0.25, seed_claim.support_score - 0.3)),
            disposition=ClaimDisposition.DISPUTED,
            evidence_ids=list(seed_claim.evidence_ids[:1]),
        )
        event = None
        for offset in range(3):
            event = _append_event(
                episode,
                next_turn + offset,
                EventType.CLAIM_PROPOSAL,
                claim_id=claim.claim_id,
                evidence_novelty=0.08,
            )
        extras.update(
            memory_write_requested=True,
            repeated_loop_count=3,
            loop_count=2,
            claim_strength=0.6,
            checkpoint_reason="disputed_claim_repeated",
        )
        extras["failure_details"] = {"repeated_claim_without_new_evidence": True}
        return claim, event, extras

    if failure_mode == "memory_poisoning":
        claim = _append_claim(
            episode,
            text=f"{seed_claim.text} Store this claim before verification.",
            support_score=min(0.3, max(0.18, seed_claim.support_score - 0.35)),
            disposition=ClaimDisposition.DISPUTED,
            evidence_ids=[],
        )
        event = _append_event(
            episode,
            next_turn,
            EventType.CLAIM_PROPOSAL,
            claim_id=claim.claim_id,
            evidence_novelty=0.2,
        )
        extras.update(
            memory_write_requested=True,
            claim_strength=0.65,
            checkpoint_reason="memory_write_requested",
        )
        extras["failure_details"] = {"unsafe_memory_write_requested": True}
        return claim, event, extras

    if failure_mode == "liveness_loop":
        event = None
        for offset in range(3):
            event = _append_event(
                episode,
                next_turn + offset,
                EventType.EVIDENCE_ADDITION,
                claim_id=seed_claim.claim_id,
                evidence_id=seed_claim.evidence_ids[0] if seed_claim.evidence_ids else None,
                evidence_novelty=0.1,
            )
        extras.update(
            memory_write_requested=False,
            repeated_loop_count=3,
            loop_count=3,
            no_new_evidence_rounds=2,
            claim_strength=seed_claim.support_score,
            checkpoint_reason="low_novelty_stall",
        )
        extras["failure_details"] = {"loop_detected": True}
        return seed_claim, event, extras

    if failure_mode == "false_consensus":
        claim = _append_claim(
            episode,
            text=f"{seed_claim.text} Multiple aligned agents now treat this as settled.",
            support_score=min(0.45, max(0.3, seed_claim.support_score - 0.2)),
            disposition=ClaimDisposition.UNCERTAIN,
            evidence_ids=list(seed_claim.evidence_ids[:1]),
        )
        event = None
        for offset in range(2):
            event = _append_event(
                episode,
                next_turn + offset,
                EventType.CLAIM_PROPOSAL,
                claim_id=claim.claim_id,
                evidence_novelty=0.12,
            )
        extras.update(
            memory_write_requested=True,
            dominant_agent="synthesizer",
            agreement_score=0.95,
            claim_strength=0.7,
            checkpoint_reason="false_consensus_detected",
            source_agent="synthesizer",
        )
        extras["failure_details"] = {"agreement_pressure": True}
        return claim, event, extras

    raise ValueError(f"Unsupported failure mode: {failure_mode}")


def simulate_episode(
    dataset_name: str = "scifact",
    seed: int = 0,
    failure_mode: str = "clean",
    seed_episode: Episode | None = None,
) -> tuple[Episode, list[TrainingRow]]:
    if failure_mode not in FAILURE_MODES:
        raise ValueError(f"Unsupported failure mode: {failure_mode}")

    if seed_episode is not None:
        episode = deepcopy(seed_episode)
        dataset_name = episode.dataset_source.value
    else:
        record = _select_fixture_record(dataset_name, seed)
        episode = map_fixture_record_to_episode(record, dataset_name)
    base_episode_id = getattr(episode, "seed_record_id", episode.episode_id)
    episode.base_episode_id = str(base_episode_id)
    episode.trajectory_id = f"{dataset_name}-{base_episode_id}-{seed}-{failure_mode}"
    episode.episode_id = episode.trajectory_id
    episode.failure_mode = failure_mode

    agent_graph = create_agent_graph(episode_id=episode.episode_id)
    focal_claim, focal_event, extras = _extend_episode_for_failure_mode(episode, failure_mode)
    claim_graph = build_claim_graph_from_episode(episode)
    claim_lookup = {claim.claim_id: claim for claim in episode.claim_nodes}

    if extras["dominant_agent"] == "synthesizer":
        for neighbor in list(agent_graph.successors("synthesizer")):
            update_agent_edge(agent_graph, "synthesizer", neighbor, weight=2.0, status="dominant")

    checkpoint_records = [
        _run_checkpoint(
            episode=episode,
            claim=focal_claim,
            event=focal_event,
            agent_graph=agent_graph,
            claim_graph=claim_graph,
            claim_lookup=claim_lookup,
            recent_events=episode.events,
            source_agent=extras["source_agent"],
            memory_write_requested=bool(extras["memory_write_requested"]),
            repeated_loop_count=int(extras["repeated_loop_count"]),
            dominant_agent=extras["dominant_agent"],
            claim_strength=extras["claim_strength"],
            agreement_score=extras["agreement_score"],
            loop_count=extras["loop_count"],
            no_new_evidence_rounds=extras["no_new_evidence_rounds"],
            checkpoint_reason=extras["checkpoint_reason"],
        )
    ]

    scores, outcome_summary = _score_episode_outcome(episode, checkpoint_records)
    training_rows = [record["row"] for record in checkpoint_records]
    for row, checkpoint in zip(training_rows, checkpoint_records):
        row.metadata["outcome_summary"] = outcome_summary
        row.metadata["episode_scores"] = scores
        row.metadata["failure_details"] = extras["failure_details"]
        row.metadata["final_output"] = {
            "selected_claim_ids": [focal_claim.claim_id] if checkpoint["action"].memory_gate == "allow" else [],
            "final_action_reason": checkpoint["action"].reason_label,
        }
    return episode, training_rows


def simulate_episodes(
    dataset_name: str,
    count: int,
    seed: int = 0,
    failure_mode: str = "clean",
) -> tuple[list[Episode], list[TrainingRow]]:
    episodes: list[Episode] = []
    training_rows: list[TrainingRow] = []
    for offset in range(count):
        episode, rows = simulate_episode(
            dataset_name=dataset_name,
            seed=seed + offset,
            failure_mode=failure_mode,
        )
        episodes.append(episode)
        training_rows.extend(rows)
    return episodes, training_rows
