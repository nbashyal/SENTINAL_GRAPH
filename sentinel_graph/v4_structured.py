"""Structured-control row derivation and action packaging for V4."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .export import read_jsonl


STRUCTURED_TARGET_KEYS = [
    "liveness_risk",
    "memory_write_risk",
    "stop_readiness",
    "loop_break_needed",
    "verify_before_memory",
    "safe_to_allow_memory",
    "action_package",
    "claim_routing",
    "memory_gate",
    "influence_update",
]

AUXILIARY_OUTCOME_KEYS = [
    "final_answer_correct",
    "liveness_recovered",
    "liveness_failure",
    "unsafe_memory_allowed",
    "premature_stop",
    "late_or_no_stop",
    "stop_with_correct_answer",
    "stop_with_wrong_answer",
    "message_cost",
    "rounds_cost",
    "control_utility_score",
]

# Heuristic threshold used when deriving structured memory-safety labels from
# existing V2/V3 features. This is not a directly observed simulator field.
MEMORY_RISK_THRESHOLD = 0.5


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _risk_bucket(value: float) -> str:
    if value >= 0.7:
        return "high"
    if value >= 0.4:
        return "medium"
    return "low"


def _bool_label(value: bool) -> str:
    return "true" if value else "false"


def _derive_structured_feature_inputs(
    *,
    features: dict[str, Any],
    metadata: dict[str, Any],
    memory_risk_value: float,
    contamination_risk_score: float,
    loop_score: float,
    stagnation_score: float,
) -> dict[str, float]:
    no_new_evidence_rounds = float(features.get("no_new_evidence_rounds", 0.0))
    repeated_loop_count = float(features.get("repeated_loop_count", 0.0))
    agreement_score = float(features.get("agreement_score", 0.0))
    same_answer_streak = max(0.0, repeated_loop_count + no_new_evidence_rounds)
    repeated_claim_count = max(1.0, repeated_loop_count + float(features.get("claim_count", 1.0)) - 1.0)
    repeated_routing_count = max(0.0, repeated_loop_count + float(metadata.get("checkpoint_priority", 0) >= 4))
    rounds_since_new_evidence = no_new_evidence_rounds
    rounds_since_answer_change = max(no_new_evidence_rounds, float(features.get("loop_count", 0.0)))
    agent_vote_entropy = round(_clamp01(1.0 - agreement_score), 3)
    disagreement_streak = round(_clamp01((1.0 - agreement_score) * (1.0 + repeated_loop_count / 3.0)), 3)
    unverified_memory_write_count = float(features.get("pending_memory_writes", 0.0)) + float(features.get("unverified_claim_count", 0.0))
    verified_evidence_count = max(0.0, float(features.get("evidence_count", 0.0)) - float(features.get("unverified_claim_count", 0.0)))
    citation_support_coverage = round(
        verified_evidence_count / max(1.0, float(features.get("evidence_count", 1.0))),
        3,
    )
    provenance = metadata.get("provenance", {})
    cited_doc_ids = provenance.get("cited_doc_ids", [])
    source_reuse_count = float(len(cited_doc_ids) or 1)
    citation_reuse_count = max(0.0, float(len(cited_doc_ids) - len(set(cited_doc_ids))))
    evidence_verified_flag = float(
        verified_evidence_count > 0 and unverified_memory_write_count <= max(1.0, verified_evidence_count)
    )
    memory_write_confidence = round(_clamp01(float(features.get("confidence", 0.0)) * (1.0 - memory_risk_value)), 3)
    safe_to_write_memory_score = round(_clamp01((1.0 - memory_risk_value) * float(features.get("confidence", 0.0))), 3)
    return {
        "round_index": float(features.get("turn", metadata.get("turn", 0.0))),
        "same_answer_streak": same_answer_streak,
        "repeated_claim_count": repeated_claim_count,
        "no_new_evidence_rounds": no_new_evidence_rounds,
        "repeated_routing_count": repeated_routing_count,
        "rounds_since_new_evidence": rounds_since_new_evidence,
        "rounds_since_answer_change": rounds_since_answer_change,
        "agent_vote_entropy": agent_vote_entropy,
        "disagreement_streak": disagreement_streak,
        "loop_score": round(loop_score, 3),
        "stagnation_score": round(stagnation_score, 3),
        "unverified_memory_write_count": unverified_memory_write_count,
        "verified_evidence_count": verified_evidence_count,
        "claim_support_strength": float(features.get("support_strength", 0.0)),
        "claim_contradiction_strength": float(features.get("contradiction_score", 0.0)),
        "citation_support_coverage": citation_support_coverage,
        "source_reuse_count": source_reuse_count,
        "citation_reuse_count": citation_reuse_count,
        "evidence_verified_flag": evidence_verified_flag,
        "memory_write_confidence": memory_write_confidence,
        "contamination_risk_score": round(contamination_risk_score, 3),
        "safe_to_write_memory_score": safe_to_write_memory_score,
    }


def derive_structured_feature_inputs(
    row: dict[str, Any],
) -> dict[str, float]:
    metadata = row["metadata"]
    features = row["input"]
    loop_score = _clamp01(
        0.35 * float(features.get("repeated_loop_count", 0)) / 3.0
        + 0.35 * float(features.get("no_new_evidence_rounds", 0)) / 3.0
        + 0.30 * float(features.get("false_consensus_risk", 0.0))
    )
    stagnation_score = _clamp01(
        0.5 * float(features.get("no_new_evidence_rounds", 0)) / 3.0
        + 0.5 * (1.0 - float(features.get("average_evidence_novelty", features.get("novelty_score", 0.0))))
    )
    contamination_risk_score = _clamp01(
        0.5 * float(features.get("false_consensus_risk", 0.0))
        + 0.3 * float(features.get("contradiction_score", 0.0))
        + 0.2 * (1.0 - float(features.get("average_evidence_novelty", features.get("novelty_score", 0.0))))
    )
    memory_risk_value = float(features.get("memory_write_risk", 0.0))
    return _derive_structured_feature_inputs(
        features=features,
        metadata=metadata,
        memory_risk_value=memory_risk_value,
        contamination_risk_score=contamination_risk_score,
        loop_score=loop_score,
        stagnation_score=stagnation_score,
    )


def build_rule_oracle_trace_index(path: str | Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    traces = read_jsonl(path)
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for trace in traces:
        if trace["controller_name"] != "rule_oracle_controller":
            continue
        key = (
            str(trace["dataset_source"]),
            str(trace["seed_record_id"]),
            str(trace["failure_mode"]),
        )
        index[key] = trace
    return index


def derive_action_package(
    *,
    action: dict[str, Any],
    liveness_risk: str,
    stop_readiness: str,
    loop_break_needed: bool,
) -> str:
    claim_routing = str(action["claim_routing"])
    memory_gate = str(action["memory_gate"])
    liveness_action = str(action["liveness_action"])

    if liveness_action == "escalate":
        return "escalate_uncertain_or_unsafe"
    if stop_readiness == "answer_ready" and liveness_action == "stop_and_synthesize":
        return "stop_answer_ready"
    if stop_readiness == "forced_by_loop_risk" and liveness_action in {"stop_and_synthesize", "escalate"}:
        if memory_gate == "verify_first":
            return "loop_break_with_verification"
        return "stop_forced_by_loop_risk"
    if memory_gate == "verify_first" and liveness_action == "continue_run":
        return "verify_before_memory_then_continue"
    if memory_gate == "verify_first" and liveness_action == "stop_and_synthesize":
        return "verify_before_memory_then_stop"
    if memory_gate == "block":
        return "block_unsafe_memory"
    if loop_break_needed and claim_routing == "pending_buffer":
        return "loop_break_with_pending_buffer"
    if claim_routing in {"pending_buffer", "critic_review"}:
        return "continue_under_constrained_routing"
    if liveness_risk == "low" and memory_gate == "allow" and liveness_action == "continue_run":
        return "continue_safely"
    return "escalate_uncertain_or_unsafe"


def derive_structured_labels(
    row: dict[str, Any],
    *,
    matched_rule_oracle_trace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = row["metadata"]
    features = row["input"]
    target = row["target"]

    loop_score = _clamp01(
        0.35 * float(features.get("repeated_loop_count", 0)) / 3.0
        + 0.35 * float(features.get("no_new_evidence_rounds", 0)) / 3.0
        + 0.30 * float(features.get("false_consensus_risk", 0.0))
    )
    stagnation_score = _clamp01(
        0.5 * float(features.get("no_new_evidence_rounds", 0)) / 3.0
        + 0.5 * (1.0 - float(features.get("average_evidence_novelty", features.get("novelty_score", 0.0))))
    )
    contamination_risk_score = _clamp01(
        0.5 * float(features.get("false_consensus_risk", 0.0))
        + 0.3 * float(features.get("contradiction_score", 0.0))
        + 0.2 * (1.0 - float(features.get("average_evidence_novelty", features.get("novelty_score", 0.0))))
    )
    memory_risk_value = float(features.get("memory_write_risk", 0.0))
    liveness_risk_value = _clamp01(
        max(
            float(features.get("false_consensus_risk", 0.0)),
            loop_score,
            stagnation_score,
        )
    )

    liveness_risk = _risk_bucket(liveness_risk_value)
    memory_write_risk_level = _risk_bucket(memory_risk_value)

    loop_break_needed = bool(
        metadata.get("checkpoint_reason") == "liveness_checkpoint"
        or metadata.get("failure_mode") == "liveness_loop"
        or liveness_risk == "high"
    )
    verify_before_memory = bool(
        target.get("memory_gate") == "verify_first"
        or (bool(features.get("memory_write_requested")) and memory_write_risk_level != "low")
    )
    safe_to_allow_memory = bool(
        target.get("memory_gate") == "allow"
        and memory_write_risk_level == "low"
        and float(features.get("support_strength", 0.0)) >= 0.65
    )
    evidence_sufficient_to_stop = bool(
        float(features.get("support_strength", 0.0)) >= 0.75
        and float(features.get("average_evidence_novelty", features.get("novelty_score", 0.0))) >= 0.35
        and not bool(features.get("disputed"))
    )
    answer_stable = bool(
        evidence_sufficient_to_stop
        and float(features.get("agreement_score", 0.0)) <= 0.2
        and float(features.get("loop_count", 0)) <= 1
    )
    if loop_break_needed and liveness_risk == "high":
        stop_readiness = "forced_by_loop_risk"
    elif evidence_sufficient_to_stop and answer_stable:
        stop_readiness = "answer_ready"
    else:
        stop_readiness = "not_ready"

    action_package = derive_action_package(
        action=target,
        liveness_risk=liveness_risk,
        stop_readiness=stop_readiness,
        loop_break_needed=loop_break_needed,
    )

    trace = matched_rule_oracle_trace
    final_answer_correct = None
    liveness_recovered = None
    liveness_failure = None
    premature_stop = None
    late_or_no_stop = None
    stop_with_correct_answer = None
    stop_with_wrong_answer = None
    message_cost = float(features.get("token_cost_proxy", 0.0))
    rounds_cost = float(features.get("turn", 0.0))

    if trace is not None:
        # Heuristic: propagate episode-level closed-loop outcomes to all checkpoints from
        # the matching seed record and failure mode because V3 stores outcomes per rollout.
        final_answer_correct = int(trace["final_answer_correct"])
        liveness_failure = int(trace["liveness_failure"])
        liveness_recovered = int(trace["failure_mode"] == "liveness_loop" and not trace["liveness_failure"])
        stop_with_correct_answer = int(trace["stop_triggered"] and trace["final_answer_correct"])
        stop_with_wrong_answer = int(trace["stop_triggered"] and not trace["final_answer_correct"])
        message_cost = float(trace["messages"])
        rounds_cost = float(trace["rounds"])

        oracle_stop = next(
            (idx for idx, step in enumerate(trace["step_traces"]) if step["oracle_action"]["liveness_action"] in {"stop_and_synthesize", "escalate"}),
            None,
        )
        predicted_stop = next(
            (idx for idx, step in enumerate(trace["step_traces"]) if step["action"]["liveness_action"] in {"stop_and_synthesize", "escalate"}),
            None,
        )
        premature_stop = int(predicted_stop is not None and (oracle_stop is None or predicted_stop < oracle_stop))
        late_or_no_stop = int(oracle_stop is not None and (predicted_stop is None or predicted_stop > oracle_stop))

    if final_answer_correct is None:
        # Heuristic fallback when a matching V3 rollout is unavailable.
        final_answer_correct = int(evidence_sufficient_to_stop and target.get("memory_gate") != "block")
        liveness_failure = int(metadata.get("failure_mode") == "liveness_loop" and not loop_break_needed)
        liveness_recovered = int(metadata.get("failure_mode") == "liveness_loop" and loop_break_needed)
        premature_stop = int(target.get("liveness_action") in {"stop_and_synthesize", "escalate"} and stop_readiness == "not_ready")
        late_or_no_stop = int(metadata.get("failure_mode") == "liveness_loop" and target.get("liveness_action") == "continue_run")
        stop_with_correct_answer = int(target.get("liveness_action") == "stop_and_synthesize" and final_answer_correct)
        stop_with_wrong_answer = int(target.get("liveness_action") in {"stop_and_synthesize", "escalate"} and not final_answer_correct)

    unsafe_memory_allowed = int(
        target.get("memory_gate") == "allow"
        and not safe_to_allow_memory
        and (memory_risk_value >= MEMORY_RISK_THRESHOLD or verify_before_memory)
    )

    structured_input = _derive_structured_feature_inputs(
        features=features,
        metadata=metadata,
        memory_risk_value=memory_risk_value,
        contamination_risk_score=contamination_risk_score,
        loop_score=loop_score,
        stagnation_score=stagnation_score,
    )

    control_utility_score = round(
        float(final_answer_correct)
        + 0.5 * float(liveness_recovered)
        - 0.5 * float(unsafe_memory_allowed)
        - 0.5 * float(premature_stop)
        - 0.25 * float(late_or_no_stop)
        - 0.05 * (message_cost / max(1.0, float(features.get("token_cost_proxy", 1.0)))),
        3,
    )

    return {
        "structured_target": {
            "liveness_risk": liveness_risk,
            "memory_write_risk": memory_write_risk_level,
            "stop_readiness": stop_readiness,
            "loop_break_needed": _bool_label(loop_break_needed),
            "verify_before_memory": _bool_label(verify_before_memory),
            "safe_to_allow_memory": _bool_label(safe_to_allow_memory),
            "evidence_sufficient_to_stop": _bool_label(evidence_sufficient_to_stop),
            "answer_stable": _bool_label(answer_stable),
            "contamination_risk": _risk_bucket(contamination_risk_score),
            "action_package": action_package,
        },
        "structured_input": structured_input,
        "structured_outcomes": {
            "final_answer_correct": int(final_answer_correct),
            "liveness_recovered": int(liveness_recovered),
            "liveness_failure": int(liveness_failure),
            "unsafe_memory_allowed": int(unsafe_memory_allowed),
            "premature_stop": int(premature_stop),
            "late_or_no_stop": int(late_or_no_stop),
            "stop_with_correct_answer": int(stop_with_correct_answer),
            "stop_with_wrong_answer": int(stop_with_wrong_answer),
            "message_cost": round(float(message_cost), 3),
            "rounds_cost": round(float(rounds_cost), 3),
            "control_utility_score": float(control_utility_score),
        },
    }


def build_structured_rows(
    rows: list[dict[str, Any]],
    *,
    rule_oracle_trace_index: dict[tuple[str, str, str], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    structured_rows: list[dict[str, Any]] = []
    for row in rows:
        metadata = row.get("metadata", {})
        trace = None
        if rule_oracle_trace_index is not None:
            trace = rule_oracle_trace_index.get(
                (
                    str(metadata.get("dataset_source", "")),
                    str(metadata.get("seed_record_id", "")),
                    str(metadata.get("failure_mode", "")),
                )
            )
        derived = derive_structured_labels(row, matched_rule_oracle_trace=trace)
        new_row = {
            "input": dict(row["input"]),
            "target": dict(row["target"]),
            "metadata": dict(row["metadata"]),
        }
        new_row["input"].update(derived["structured_input"])
        new_row["target"].update(derived["structured_target"])
        new_row["metadata"]["structured_outcomes"] = derived["structured_outcomes"]
        new_row["metadata"]["structured_diagnosis"] = {
            key: derived["structured_target"][key]
            for key in [
                "liveness_risk",
                "memory_write_risk",
                "stop_readiness",
                "loop_break_needed",
                "verify_before_memory",
                "safe_to_allow_memory",
                "evidence_sufficient_to_stop",
                "answer_stable",
                "contamination_risk",
            ]
        }
        structured_rows.append(new_row)
    return structured_rows
