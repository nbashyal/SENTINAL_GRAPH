"""Feature extraction helpers for controller checkpoints."""

from __future__ import annotations

from typing import Any

from .risk import score_false_consensus_risk, score_memory_write_risk
from .schemas import ControllerState, TrainingRow


SOURCE_AGENT_CODES = {
    "orchestrator": 0,
    "retriever": 1,
    "extractor": 2,
    "synthesizer": 3,
    "critic": 4,
}

EVENT_TYPE_CODES = {
    "task_decomposition": 0,
    "claim_proposal": 1,
    "evidence_addition": 2,
}

FAILURE_MODE_CODES = {
    "clean": 0,
    "contamination_overclaim": 1,
    "citation_laundering": 2,
    "memory_poisoning": 3,
    "liveness_loop": 4,
    "false_consensus": 5,
}


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    return float(value)


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    return int(value)


def checkpoint_to_feature_dict(
    state: ControllerState,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, float | int]:
    metadata = metadata or {}
    graph_summary = metadata.get("graph_summary", {})
    risk_summary = metadata.get("risk_summary", {})
    episode_scores = metadata.get("episode_scores", {})

    source_agent = str(metadata.get("source_agent", "orchestrator"))
    event_type = str(metadata.get("event_type", "claim_proposal"))
    claim_strength = _safe_float(metadata.get("claim_strength"), state.support_strength)
    confidence = max(0.0, min(1.0, state.support_strength * (1.0 - int(state.disputed))))
    token_cost_proxy = (
        _safe_int(graph_summary.get("claim_count"))
        + _safe_int(graph_summary.get("evidence_count"))
        + int(state.turn)
    )

    return {
        "turn": state.turn,
        "max_turns": 8,
        "support_strength": state.support_strength,
        "evidence_count": state.evidence_count,
        "novelty_score": state.novelty_score,
        "disputed": int(state.disputed),
        "memory_write_requested": int(state.memory_write_requested),
        "repeated_loop_count": state.repeated_loop_count,
        "failure_mode_code": FAILURE_MODE_CODES.get(state.failure_mode, -1),
        "false_consensus_risk": score_false_consensus_risk(state),
        "memory_write_risk": score_memory_write_risk(state),
        "claim_count": _safe_int(graph_summary.get("claim_count")),
        "unverified_claim_count": _safe_int(graph_summary.get("unverified_claim_count")),
        "disputed_claim_count": _safe_int(graph_summary.get("disputed_claim_count")),
        "pending_memory_writes": _safe_int(graph_summary.get("pending_memory_writes")),
        "average_support_score": _safe_float(graph_summary.get("average_support_score")),
        "max_claim_risk": _safe_float(risk_summary.get("max_claim_risk")),
        "mean_claim_risk": _safe_float(risk_summary.get("mean_claim_risk")),
        "average_evidence_novelty": _safe_float(graph_summary.get("average_novelty")),
        "max_agent_risk": _safe_float(risk_summary.get("max_agent_risk")),
        "mean_agent_risk": _safe_float(risk_summary.get("mean_agent_risk")),
        "high_risk_agent_count": _safe_int(risk_summary.get("high_risk_agent_count")),
        "dominant_agent_risk": _safe_float(risk_summary.get("dominant_agent_risk")),
        "max_outgoing_influence": _safe_float(graph_summary.get("max_outgoing_influence")),
        "trusted_core_lambda2": _safe_float(graph_summary.get("trusted_core_lambda2")),
        "source_agent_code": SOURCE_AGENT_CODES.get(source_agent, -1),
        "event_type_code": EVENT_TYPE_CODES.get(event_type, -1),
        "claim_strength": claim_strength,
        "confidence": round(confidence, 3),
        "contradiction_score": float(int(state.disputed)),
        "agreement_score": _safe_float(metadata.get("agreement_score")),
        "loop_count": _safe_int(metadata.get("loop_count"), state.repeated_loop_count),
        "no_new_evidence_rounds": _safe_int(metadata.get("no_new_evidence_rounds")),
        "token_cost_proxy": token_cost_proxy,
        "episode_success_score": _safe_float(episode_scores.get("episode_success_score")),
    }


def state_to_feature_dict(
    state: ControllerState,
    metadata: dict[str, Any] | None = None,
) -> dict[str, float | int]:
    return checkpoint_to_feature_dict(state, metadata=metadata)


def training_row_to_feature_dict(row: TrainingRow) -> dict[str, Any]:
    payload = dict(row.input)
    payload["episode_id"] = row.metadata.get("episode_id")
    payload["trajectory_id"] = row.metadata.get("trajectory_id")
    payload["turn"] = row.metadata.get("turn")
    payload["failure_mode"] = row.metadata.get("failure_mode")
    payload["outcome_summary"] = row.metadata.get("outcome_summary")
    payload["target_claim_routing"] = row.target.get("claim_routing")
    payload["target_memory_gate"] = row.target.get("memory_gate")
    payload["target_influence_update"] = row.target.get("influence_update")
    payload["target_liveness_action"] = row.target.get("liveness_action")
    payload["target_reason_label"] = row.target.get("reason_label")
    return payload
