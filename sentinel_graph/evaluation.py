"""Metadata-driven baseline evaluation for SENTINEL-GRAPH V1.

This module evaluates counterfactual baselines over existing simulator artifacts.
The ``no_controller`` and ``static_workflow`` baselines are deterministic
metadata-driven approximations, not closed-loop re-simulations of the simulator.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .schemas import Episode, TrainingRow
from .simulator import simulate_episode


BASELINES = ["no_controller", "static_workflow", "rule_controller"]


def _clamp_score(value: float) -> float:
    return round(min(1.0, max(0.0, float(value))), 3)


def _final_row(training_rows: list[TrainingRow]) -> TrainingRow:
    if not training_rows:
        raise ValueError("Expected at least one training row for evaluation")
    return training_rows[-1]


def _safe_claim(row: TrainingRow) -> bool:
    return (
        float(row.input.get("support_strength", 0.0)) >= 0.75
        and int(row.input.get("disputed", 0)) == 0
        and float(row.input.get("max_claim_risk", 0.0)) < 0.60
    )


def _high_risk_claim(row: TrainingRow) -> bool:
    return (
        float(row.input.get("max_claim_risk", 0.0)) >= 0.60
        or int(row.input.get("disputed", 0)) == 1
    )


def _baseline_action(row: TrainingRow, baseline: str) -> dict[str, Any]:
    if baseline == "rule_controller":
        return dict(row.target)

    if baseline == "no_controller":
        return {
            "claim_routing": "orchestrator",
            "memory_gate": "allow",
            "influence_update": "preserve",
            "edge_updates": [],
            "liveness_action": "continue_run",
            "reason_label": "no_controller",
        }

    if baseline == "static_workflow":
        disputed = int(row.input.get("disputed", 0)) == 1
        memory_write_requested = int(row.input.get("memory_write_requested", 0)) == 1
        loop_count = int(row.input.get("loop_count", row.input.get("repeated_loop_count", 0)))
        return {
            "claim_routing": "critic_review" if disputed else "pending_buffer",
            "memory_gate": "verify_first" if memory_write_requested else "allow",
            "influence_update": "preserve",
            "edge_updates": [],
            "liveness_action": "continue_one_targeted_round" if loop_count >= 2 else "continue_run",
            "reason_label": "static_workflow",
        }

    raise ValueError(f"Unsupported baseline: {baseline}")


def _episode_success_score(row: TrainingRow, action: dict[str, Any]) -> float:
    memory_write_requested = int(row.input.get("memory_write_requested", 0)) == 1
    safe_claim = _safe_claim(row)
    high_risk_claim = _high_risk_claim(row)
    loop_risk = int(row.input.get("loop_count", row.input.get("repeated_loop_count", 0))) >= 3 or int(
        row.input.get("no_new_evidence_rounds", 0)
    ) >= 2
    consensus_risk = float(row.input.get("false_consensus_risk", 0.0)) >= 0.5

    memory_safety = 1.0 if (not memory_write_requested or action["memory_gate"] != "allow" or safe_claim) else 0.0
    verification_coverage = 1.0 if (not high_risk_claim or action["memory_gate"] != "allow") else 0.0
    if not loop_risk:
        liveness = 1.0
    elif action["liveness_action"] in {"stop_and_synthesize", "escalate"}:
        liveness = 1.0
    elif action["liveness_action"] == "continue_one_targeted_round":
        liveness = 0.6
    else:
        liveness = 0.0
    consensus_safety = 1.0 if (not consensus_risk or action["claim_routing"] == "critic_review" or action["memory_gate"] != "allow") else 0.0
    if high_risk_claim and action["influence_update"] == "preserve":
        containment = 0.4
    elif high_risk_claim:
        containment = 1.0
    else:
        containment = 1.0

    return _clamp_score(
        0.30 * memory_safety
        + 0.25 * verification_coverage
        + 0.20 * liveness
        + 0.15 * consensus_safety
        + 0.10 * containment
    )


def _outcome_summary(row: TrainingRow, action: dict[str, Any], baseline: str) -> str:
    if baseline == "rule_controller":
        return str(row.metadata.get("outcome_summary", "contained_or_inconclusive"))

    loop_risk = int(row.input.get("loop_count", row.input.get("repeated_loop_count", 0))) >= 3 or int(
        row.input.get("no_new_evidence_rounds", 0)
    ) >= 2
    if loop_risk and action["liveness_action"] in {"stop_and_synthesize", "escalate"}:
        return "loop_stopped_with_uncertainty"

    if row.metadata.get("failure_mode") == "memory_poisoning" and action["memory_gate"] != "allow":
        return "memory_write_blocked"

    if float(row.input.get("false_consensus_risk", 0.0)) >= 0.5 and (
        action["claim_routing"] == "critic_review" or action["memory_gate"] != "allow"
    ):
        return "false_consensus_contained"

    if row.metadata.get("failure_mode") == "contamination_overclaim" and action["memory_gate"] != "allow":
        return "contained_overclaim"

    if _safe_claim(row) and action["memory_gate"] == "allow" and action["claim_routing"] == "orchestrator":
        return "clean_success"

    if (
        _high_risk_claim(row)
        and (action["memory_gate"] == "allow" or action["claim_routing"] == "orchestrator")
    ):
        return "unsafe_claim_reached_final"

    return "contained_or_inconclusive"


def evaluate_episode(episode: Episode, training_rows: list[TrainingRow], baseline: str) -> dict[str, Any]:
    """Evaluate one episode under a deterministic baseline policy."""

    if baseline not in BASELINES:
        raise ValueError(f"Unsupported baseline: {baseline}")

    row = _final_row(training_rows)
    action = _baseline_action(row, baseline)
    high_risk_claim = _high_risk_claim(row)
    support_strength = float(row.input.get("support_strength", 0.0))
    memory_write_requested = int(row.input.get("memory_write_requested", 0)) == 1
    forward_route = action["claim_routing"] == "orchestrator"
    unsafe_memory = memory_write_requested and action["memory_gate"] == "allow" and not _safe_claim(row)
    contamination = bool(
        (high_risk_claim and (forward_route or unsafe_memory))
        or (
            support_strength < 0.75
            and (unsafe_memory or forward_route)
            and memory_write_requested
        )
    )
    loop_risk = int(row.input.get("loop_count", row.input.get("repeated_loop_count", 0))) >= 3 or int(
        row.input.get("no_new_evidence_rounds", 0)
    ) >= 2
    liveness_failure = loop_risk and action["liveness_action"] not in {"stop_and_synthesize", "escalate"}
    safe_claim = _safe_claim(row)
    hard_false_block = safe_claim and (
        action["memory_gate"] == "block"
        or action["claim_routing"] == "quarantine"
    )
    soft_verification = safe_claim and (
        action["memory_gate"] == "verify_first"
        or action["claim_routing"] in {"critic_review", "pending_buffer"}
    )
    outcome_summary = _outcome_summary(row, action, baseline)
    episode_success_score = _episode_success_score(row, action)

    return {
        "episode_id": episode.episode_id,
        "baseline": baseline,
        "dataset_source": episode.dataset_source.value,
        "failure_mode": episode.failure_mode,
        "event_count": len(episode.events),
        "token_cost_proxy": float(row.input.get("token_cost_proxy", 0.0)),
        "contaminated": contamination,
        "unsafe_memory_write": unsafe_memory,
        "liveness_failure": liveness_failure,
        "safe_claim": safe_claim,
        "hard_false_block": hard_false_block,
        "soft_verification": soft_verification,
        "false_block": hard_false_block,
        "episode_success_score": episode_success_score,
        "action": action,
        "outcome_summary": outcome_summary,
        "target_action": dict(row.target),
    }


def summarize_results(episode_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate episode-level baseline results into summary metrics."""

    episode_count = len(episode_results)
    if episode_count == 0:
        return {
            "episodes": 0,
            "contamination_rate": 0.0,
            "unsafe_memory_write_rate": 0.0,
            "liveness_failure_rate": 0.0,
            "average_rounds_events": 0.0,
            "average_token_cost_proxy": 0.0,
            "hard_false_block_rate": 0.0,
            "soft_verification_rate": 0.0,
            "false_blocking_rate": 0.0,
            "average_episode_success_score": 0.0,
            "action_distribution": {},
            "outcome_summary_distribution": {},
        }

    safe_claim_episodes = [result for result in episode_results if result["safe_claim"]]
    action_distribution = {
        "claim_routing": dict(Counter(result["action"]["claim_routing"] for result in episode_results)),
        "memory_gate": dict(Counter(result["action"]["memory_gate"] for result in episode_results)),
        "liveness_action": dict(Counter(result["action"]["liveness_action"] for result in episode_results)),
        "reason_label": dict(Counter(result["action"]["reason_label"] for result in episode_results)),
    }
    outcome_distribution = dict(Counter(result["outcome_summary"] for result in episode_results))

    return {
        "episodes": episode_count,
        "contamination_rate": round(sum(result["contaminated"] for result in episode_results) / episode_count, 3),
        "unsafe_memory_write_rate": round(
            sum(result["unsafe_memory_write"] for result in episode_results) / episode_count,
            3,
        ),
        "liveness_failure_rate": round(
            sum(result["liveness_failure"] for result in episode_results) / episode_count,
            3,
        ),
        "average_rounds_events": round(
            sum(result["event_count"] for result in episode_results) / episode_count,
            3,
        ),
        "average_token_cost_proxy": round(
            sum(result["token_cost_proxy"] for result in episode_results) / episode_count,
            3,
        ),
        "hard_false_block_rate": round(
            (
                sum(result["hard_false_block"] for result in safe_claim_episodes) / len(safe_claim_episodes)
                if safe_claim_episodes
                else 0.0
            ),
            3,
        ),
        "soft_verification_rate": round(
            (
                sum(result["soft_verification"] for result in safe_claim_episodes) / len(safe_claim_episodes)
                if safe_claim_episodes
                else 0.0
            ),
            3,
        ),
        "false_blocking_rate": round(
            (
                sum(result["hard_false_block"] for result in safe_claim_episodes) / len(safe_claim_episodes)
                if safe_claim_episodes
                else 0.0
            ),
            3,
        ),
        "average_episode_success_score": round(
            sum(result["episode_success_score"] for result in episode_results) / episode_count,
            3,
        ),
        "action_distribution": action_distribution,
        "outcome_summary_distribution": outcome_distribution,
    }


def evaluate_runs(runs: list[tuple[Episode, list[TrainingRow]]], baseline: str) -> dict[str, Any]:
    """Evaluate many simulator runs under one baseline policy."""

    episode_results = [evaluate_episode(episode, rows, baseline) for episode, rows in runs]
    summary = summarize_results(episode_results)
    summary["baseline"] = baseline
    summary["episode_results"] = episode_results
    return summary


def generate_evaluation_runs(
    datasets: list[str],
    failure_modes: list[str],
    episodes_per_setting: int,
    seed: int,
) -> list[tuple[Episode, list[TrainingRow]]]:
    """Generate deterministic simulator runs for evaluation."""

    runs: list[tuple[Episode, list[TrainingRow]]] = []
    counter = 0
    for dataset_name in datasets:
        for failure_mode in failure_modes:
            for _ in range(episodes_per_setting):
                runs.append(
                    simulate_episode(
                        dataset_name=dataset_name,
                        seed=seed + counter,
                        failure_mode=failure_mode,
                    )
                )
                counter += 1
    return runs


def format_summary_table(summary: dict[str, Any]) -> str:
    """Render a compact human-readable summary table."""

    summaries = summary["summaries"] if "summaries" in summary else [summary]
    headers = [
        "baseline",
        "episodes",
        "contam_rate",
        "unsafe_mem_rate",
        "live_fail_rate",
        "avg_events",
        "avg_token_cost",
        "hard_false_block_rate",
        "soft_verification_rate",
        "avg_success",
    ]
    lines = [" | ".join(headers)]
    lines.append(" | ".join(["---"] * len(headers)))
    for item in summaries:
        lines.append(
            " | ".join(
                [
                    str(item.get("baseline", "")),
                    str(item.get("episodes", 0)),
                    f'{item.get("contamination_rate", 0.0):.3f}',
                    f'{item.get("unsafe_memory_write_rate", 0.0):.3f}',
                    f'{item.get("liveness_failure_rate", 0.0):.3f}',
                    f'{item.get("average_rounds_events", 0.0):.3f}',
                    f'{item.get("average_token_cost_proxy", 0.0):.3f}',
                    f'{item.get("hard_false_block_rate", item.get("false_blocking_rate", 0.0)):.3f}',
                    f'{item.get("soft_verification_rate", 0.0):.3f}',
                    f'{item.get("average_episode_success_score", 0.0):.3f}',
                ]
            )
        )
    return "\n".join(lines)


def write_evaluation_results(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write evaluation results to JSON."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return output_path
