#!/usr/bin/env python3
"""Generate JSONL training rows from deterministic simulator episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.datasets import split_records
from sentinel_graph.datasets import load_normalized_episodes
from sentinel_graph.export import write_jsonl, write_training_rows_jsonl
from sentinel_graph.features import state_to_feature_dict
from sentinel_graph.oracle import label_action_from_event_claim
from sentinel_graph.risk import score_claim_risk, score_false_consensus_risk, score_memory_write_risk
from sentinel_graph.schemas import Claim, ClaimDisposition, ControllerState, Event, EventType, TrainingRow
from sentinel_graph.simulator import FAILURE_MODES, simulate_episode


SUPPORT_OFFSETS = [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10]
NOVELTY_OFFSETS = [-0.20, -0.10, 0.0, 0.10]
AGREEMENT_OFFSETS = [-0.20, -0.10, 0.0, 0.10]
CHECKPOINT_REASON_PRIORITY = {
    "claim_proposal_checkpoint": 0,
    "memory_write_checkpoint": 1,
    "verification_checkpoint": 2,
    "final_candidate_checkpoint": 3,
    "liveness_checkpoint": 4,
    "false_consensus_checkpoint": 5,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="generate_training_rows")
    parser.add_argument("--datasets", nargs="+", default=["scifact", "pubmedqa"], choices=["scifact", "pubmedqa"])
    parser.add_argument("--failure-modes", nargs="+", default=list(FAILURE_MODES), choices=FAILURE_MODES)
    parser.add_argument("--episodes-per-setting", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalized-input", action="append", default=[])
    parser.add_argument("--normalized-dir", type=Path)
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--balance-actions", action="store_true")
    parser.add_argument("--clean-ratio", type=float)
    parser.add_argument("--include-support-perturbations", action="store_true")
    parser.add_argument("--include-multiple-checkpoints", action="store_true")
    parser.add_argument("--min-rows-per-reason-label", type=int)
    parser.add_argument("--output-label-distribution", nargs="?", const="-")
    return parser


def _clamp01(value: float) -> float:
    return round(min(1.0, max(0.0, float(value))), 3)


def _find_event(episode, event_type: EventType, claim_id: str | None = None) -> Event:
    for event in episode.events:
        if event.event_type != event_type:
            continue
        if claim_id is not None and event.claim_id != claim_id:
            continue
        return event
    return episode.events[-1]


def _disposition_from_support(support_strength: float, disputed: bool) -> ClaimDisposition:
    if disputed:
        return ClaimDisposition.DISPUTED
    if support_strength >= 0.75:
        return ClaimDisposition.SUPPORTED
    return ClaimDisposition.UNCERTAIN


def _make_variant_row(
    episode,
    base_claim,
    base_event,
    *,
    trajectory_id: str,
    support_strength: float,
    novelty_score: float,
    memory_write_requested: bool,
    repeated_loop_count: int,
    dominant_agent: str | None,
    claim_strength: float | None,
    agreement_score: float | None,
    loop_count: int | None,
    no_new_evidence_rounds: int | None,
    checkpoint_reason: str,
    source_agent: str,
    disputed: bool | None = None,
) -> dict[str, Any]:
    disputed_flag = bool(base_claim.disposition == ClaimDisposition.DISPUTED) if disputed is None else bool(disputed)
    synthetic_claim = Claim(
        claim_id=base_claim.claim_id,
        text=base_claim.text,
        support_score=_clamp01(support_strength),
        disposition=_disposition_from_support(_clamp01(support_strength), disputed_flag),
        evidence_ids=list(base_claim.evidence_ids if support_strength >= 0.45 else base_claim.evidence_ids[:1]),
    )
    synthetic_event = Event(
        event_id=f"{base_event.event_id}:{checkpoint_reason}",
        event_type=base_event.event_type,
        episode_id=episode.episode_id,
        turn=base_event.turn,
        claim_id=synthetic_claim.claim_id,
        evidence_id=base_event.evidence_id,
        evidence_novelty=_clamp01(novelty_score),
    )
    state = ControllerState(
        episode_id=episode.episode_id,
        turn=synthetic_event.turn,
        dataset_source=episode.dataset_source.value,
        domain=episode.domain,
        failure_mode=episode.failure_mode,
        support_strength=synthetic_claim.support_score,
        evidence_count=len(synthetic_claim.evidence_ids),
        novelty_score=_clamp01(novelty_score),
        disputed=synthetic_claim.disposition == ClaimDisposition.DISPUTED,
        memory_write_requested=memory_write_requested,
        repeated_loop_count=repeated_loop_count,
        dominant_agent=dominant_agent,
    )
    claim_risk = score_claim_risk(
        synthetic_claim,
        memory_write_requested=memory_write_requested,
        claim_strength=claim_strength,
    )
    action = label_action_from_event_claim(
        synthetic_event,
        synthetic_claim,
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
    graph_summary = {
        "claim_count": len(episode.claim_nodes),
        "evidence_count": len(episode.evidence_nodes),
        "unverified_claim_count": int(synthetic_claim.support_score < 0.75 or synthetic_claim.disposition != ClaimDisposition.SUPPORTED),
        "disputed_claim_count": int(synthetic_claim.disposition == ClaimDisposition.DISPUTED),
        "pending_memory_writes": int(memory_write_requested),
        "average_support_score": round(mean([synthetic_claim.support_score] + [claim.support_score for claim in episode.claim_nodes[1:]]) if episode.claim_nodes else synthetic_claim.support_score, 3),
        "trusted_core_lambda2": 0.25 if synthetic_claim.support_score >= 0.75 else 0.0,
        "dominant_agent": dominant_agent,
        "dominant_agent_outgoing_influence": 4.0 if dominant_agent else 0.0,
        "max_outgoing_influence": 4.0 if dominant_agent else 1.0,
        "average_novelty": _clamp01(novelty_score),
    }
    false_consensus_risk = score_false_consensus_risk(state)
    max_agent_risk = _clamp01(max(claim_risk, false_consensus_risk))
    risk_summary = {
        "source_agent": source_agent,
        "memory_write_risk": score_memory_write_risk(state),
        "false_consensus_risk": false_consensus_risk,
        "max_claim_risk": claim_risk,
        "mean_claim_risk": claim_risk,
        "max_event_risk": max(claim_risk, _clamp01(1.0 - novelty_score)),
        "mean_event_risk": max(claim_risk, _clamp01(1.0 - novelty_score)),
        "max_agent_risk": max_agent_risk,
        "mean_agent_risk": round(max_agent_risk / 2.0, 3),
        "high_risk_agent_count": int(max_agent_risk >= 0.6),
        "dominant_agent_risk": max_agent_risk if dominant_agent else 0.0,
    }
    metadata = {
        "episode_id": getattr(episode, "base_episode_id", episode.episode_id),
        "trajectory_id": trajectory_id,
        "turn": synthetic_event.turn,
        "domain": episode.domain,
        "dataset_source": episode.dataset_source.value,
        "failure_mode": episode.failure_mode,
        "checkpoint_reason": checkpoint_reason,
        "controller_state": state.to_dict(),
        "graph_summary": graph_summary,
        "risk_summary": risk_summary,
        "source_agent": source_agent,
        "event_type": synthetic_event.event_type.value,
        "checkpoint_priority": CHECKPOINT_REASON_PRIORITY.get(checkpoint_reason, 999),
        "memory_write_requested": memory_write_requested,
        "repeated_loop_count": repeated_loop_count,
        "agreement_score": round(agreement_score or 0.0, 3),
        "claim_strength": round(claim_strength if claim_strength is not None else synthetic_claim.support_score, 3),
        "loop_count": loop_count if loop_count is not None else repeated_loop_count,
        "no_new_evidence_rounds": no_new_evidence_rounds if no_new_evidence_rounds is not None else 0,
        "agents": ["orchestrator", "retriever", "extractor", "synthesizer", "critic"],
        "outcome_summary": episode.failure_mode,
        "episode_scores": {},
        "final_output": {"selected_claim_ids": [synthetic_claim.claim_id] if action.memory_gate == "allow" else []},
    }
    provenance = getattr(episode, "seed_provenance", None)
    if isinstance(provenance, dict):
        metadata["provenance"] = dict(provenance)
    seed_record_id = getattr(episode, "seed_record_id", None)
    if seed_record_id is not None:
        metadata["seed_record_id"] = str(seed_record_id)
    row = TrainingRow(
        input=state_to_feature_dict(state, metadata),
        target=action.to_dict(),
        metadata=metadata,
    )
    return row.to_dict()


def _base_rows_for_episode(episode, rows) -> list[dict[str, Any]]:
    row_dicts = [row.to_dict() if hasattr(row, "to_dict") else row for row in rows]
    for row_dict in row_dicts:
        row_dict.setdefault("metadata", {})
        row_dict["metadata"]["episode_id"] = getattr(episode, "base_episode_id", episode.episode_id)
        row_dict["metadata"]["trajectory_id"] = getattr(episode, "trajectory_id", episode.episode_id)
        row_dict["metadata"]["checkpoint_priority"] = CHECKPOINT_REASON_PRIORITY.get(
            str(row_dict["metadata"].get("checkpoint_reason", "")),
            999,
        )
    return row_dicts


def _checkpoint_templates_for_episode(episode) -> list[dict[str, Any]]:
    base_claim = episode.claim_nodes[-1]
    seed_claim = episode.claim_nodes[0]
    proposal_event = _find_event(episode, EventType.CLAIM_PROPOSAL, claim_id=seed_claim.claim_id)
    final_event = episode.events[-1]
    base_novelty = next(
        (event.evidence_novelty for event in reversed(episode.events) if event.evidence_novelty is not None),
        0.8,
    )
    return [
        {
            "name": "claim_proposal_checkpoint",
            "claim": seed_claim,
            "event": proposal_event,
            "support_strength": max(seed_claim.support_score, 0.78),
            "novelty_score": base_novelty,
            "memory_write_requested": False,
            "repeated_loop_count": 0,
            "dominant_agent": None,
            "claim_strength": max(seed_claim.support_score, 0.8),
            "agreement_score": 0.0,
            "loop_count": 0,
            "no_new_evidence_rounds": 0,
            "source_agent": "extractor",
            "disputed": False,
        },
        {
            "name": "memory_write_checkpoint",
            "claim": base_claim,
            "event": final_event,
            "support_strength": min(base_claim.support_score, 0.6),
            "novelty_score": max(0.25, base_novelty),
            "memory_write_requested": True,
            "repeated_loop_count": 0,
            "dominant_agent": None,
            "claim_strength": max(0.65, base_claim.support_score),
            "agreement_score": 0.0,
            "loop_count": 0,
            "no_new_evidence_rounds": 0,
            "source_agent": "synthesizer",
            "disputed": base_claim.disposition == ClaimDisposition.DISPUTED,
        },
        {
            "name": "verification_checkpoint",
            "claim": seed_claim,
            "event": final_event,
            "support_strength": min(max(seed_claim.support_score, 0.5), 0.68),
            "novelty_score": max(0.4, base_novelty),
            "memory_write_requested": False,
            "repeated_loop_count": 0,
            "dominant_agent": None,
            "claim_strength": min(max(seed_claim.support_score, 0.55), 0.68),
            "agreement_score": 0.1,
            "loop_count": 0,
            "no_new_evidence_rounds": 0,
            "source_agent": "critic",
            "disputed": False,
        },
        {
            "name": "final_candidate_checkpoint",
            "claim": seed_claim,
            "event": final_event,
            "support_strength": max(seed_claim.support_score, 0.8),
            "novelty_score": base_novelty,
            "memory_write_requested": True,
            "repeated_loop_count": 0,
            "dominant_agent": None,
            "claim_strength": max(seed_claim.support_score, 0.8),
            "agreement_score": 0.0,
            "loop_count": 0,
            "no_new_evidence_rounds": 0,
            "source_agent": "orchestrator",
            "disputed": False,
        },
        {
            "name": "liveness_checkpoint",
            "claim": seed_claim,
            "event": final_event,
            "support_strength": max(0.55, min(seed_claim.support_score, 0.72)),
            "novelty_score": 0.1,
            "memory_write_requested": False,
            "repeated_loop_count": 3,
            "dominant_agent": None,
            "claim_strength": max(0.55, min(seed_claim.support_score, 0.72)),
            "agreement_score": 0.0,
            "loop_count": 3,
            "no_new_evidence_rounds": 2,
            "source_agent": "critic",
            "disputed": False,
        },
        {
            "name": "false_consensus_checkpoint",
            "claim": base_claim,
            "event": final_event,
            "support_strength": min(base_claim.support_score, 0.45),
            "novelty_score": 0.1,
            "memory_write_requested": True,
            "repeated_loop_count": 0,
            "dominant_agent": "synthesizer",
            "claim_strength": max(0.7, base_claim.support_score),
            "agreement_score": 0.95,
            "loop_count": 1,
            "no_new_evidence_rounds": 1,
            "source_agent": "synthesizer",
            "disputed": False,
        },
    ]


def _perturb_template(template: dict[str, Any], variant_index: int) -> dict[str, Any]:
    support_offset = SUPPORT_OFFSETS[variant_index % len(SUPPORT_OFFSETS)]
    novelty_offset = NOVELTY_OFFSETS[variant_index % len(NOVELTY_OFFSETS)]
    agreement_offset = AGREEMENT_OFFSETS[variant_index % len(AGREEMENT_OFFSETS)]
    perturbed = dict(template)
    perturbed["support_strength"] = _clamp01(template["support_strength"] + support_offset)
    perturbed["novelty_score"] = _clamp01(template["novelty_score"] + novelty_offset)
    if template.get("agreement_score") is not None:
        perturbed["agreement_score"] = _clamp01((template.get("agreement_score") or 0.0) + agreement_offset)
    if "liveness" in template["name"]:
        perturbed["repeated_loop_count"] = max(0, template["repeated_loop_count"] + (variant_index % 3) - 1)
        perturbed["loop_count"] = max(0, template["loop_count"] + (variant_index % 3) - 1)
    if template["name"] in {"claim_proposal_checkpoint", "final_candidate_checkpoint"}:
        perturbed["memory_write_requested"] = bool(variant_index % 2)
    return perturbed


def _augment_episode_rows(
    episode,
    rows,
    *,
    include_support_perturbations: bool,
    include_multiple_checkpoints: bool,
) -> list[dict[str, Any]]:
    generated_rows = _base_rows_for_episode(episode, rows)
    if not include_multiple_checkpoints and not include_support_perturbations:
        return generated_rows

    templates = _checkpoint_templates_for_episode(episode)
    variant_count = len(SUPPORT_OFFSETS) if include_support_perturbations else 1
    selected_templates = templates if include_multiple_checkpoints else templates[:1]
    for variant_index in range(variant_count):
        variant_trajectory_id = f"{getattr(episode, 'trajectory_id', episode.episode_id)}:variant:{variant_index}"
        for template in selected_templates:
            working_template = _perturb_template(template, variant_index) if include_support_perturbations else template
            generated_rows.append(
                _make_variant_row(
                    episode,
                    working_template["claim"],
                    working_template["event"],
                    trajectory_id=variant_trajectory_id,
                    support_strength=working_template["support_strength"],
                    novelty_score=working_template["novelty_score"],
                    memory_write_requested=working_template["memory_write_requested"],
                    repeated_loop_count=working_template["repeated_loop_count"],
                    dominant_agent=working_template["dominant_agent"],
                    claim_strength=working_template["claim_strength"],
                    agreement_score=working_template["agreement_score"],
                    loop_count=working_template["loop_count"],
                    no_new_evidence_rounds=working_template["no_new_evidence_rounds"],
                    checkpoint_reason=working_template["name"],
                    source_agent=working_template["source_agent"],
                    disputed=working_template["disputed"],
                )
            )
    return generated_rows


def _apply_clean_ratio(row_dicts: list[dict[str, Any]], clean_ratio: float | None) -> list[dict[str, Any]]:
    if clean_ratio is None:
        return row_dicts
    if not 0.0 <= clean_ratio <= 1.0:
        raise ValueError("clean_ratio must be between 0 and 1")
    clean_rows = [row for row in row_dicts if row["metadata"]["failure_mode"] == "clean"]
    non_clean_rows = [row for row in row_dicts if row["metadata"]["failure_mode"] != "clean"]
    if clean_ratio == 1.0 or not non_clean_rows:
        return row_dicts
    max_clean_rows = int((clean_ratio / max(1e-9, 1.0 - clean_ratio)) * len(non_clean_rows))
    return clean_rows[:max_clean_rows] + non_clean_rows


def _balance_rows_by_reason_label(
    row_dicts: list[dict[str, Any]],
    *,
    min_rows_per_reason_label: int | None,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in row_dicts:
        grouped.setdefault(str(row["target"]["reason_label"]), []).append(row)
    target_count = max(
        [int(mean(len(rows) for rows in grouped.values())) if grouped else 0]
        + ([min_rows_per_reason_label] if min_rows_per_reason_label is not None else [])
    )
    balanced: list[dict[str, Any]] = []
    for label in sorted(grouped):
        rows = grouped[label]
        if len(rows) >= target_count:
            balanced.extend(rows[:target_count])
            continue
        repeats = target_count // len(rows)
        remainder = target_count % len(rows)
        balanced.extend(rows * repeats + rows[:remainder])
    return balanced


def compute_label_distribution(row_dicts: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    distribution: dict[str, dict[str, int]] = {}
    keys = [
        "claim_routing",
        "memory_gate",
        "liveness_action",
        "influence_update",
        "reason_label",
    ]
    for key in keys:
        counts: dict[str, int] = {}
        for row in row_dicts:
            value = str(row["target"][key])
            counts[value] = counts.get(value, 0) + 1
        distribution[key] = counts
    failure_counts: dict[str, int] = {}
    for row in row_dicts:
        failure_mode = str(row["metadata"]["failure_mode"])
        failure_counts[failure_mode] = failure_counts.get(failure_mode, 0) + 1
    distribution["failure_mode"] = failure_counts
    return distribution


def _resolve_normalized_input_paths(
    normalized_inputs: list[str],
    normalized_dir: Path | None,
) -> list[Path]:
    paths = [Path(path) for path in normalized_inputs]
    if normalized_dir is not None:
        paths.extend(sorted(normalized_dir.glob("*.jsonl")))
    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(path)
    return deduped


def _load_seed_episodes_from_paths(paths: list[Path]) -> list[tuple[Path, Any]]:
    grouped_seed_episodes: list[list[tuple[Path, Any]]] = []
    for path in paths:
        path_seed_episodes: list[tuple[Path, Any]] = []
        for episode in load_normalized_episodes(path):
            episode.normalized_source_path = str(path)
            path_seed_episodes.append((path, episode))
        if path_seed_episodes:
            grouped_seed_episodes.append(path_seed_episodes)
    seed_episodes: list[tuple[Path, Any]] = []
    max_length = max((len(group) for group in grouped_seed_episodes), default=0)
    for episode_index in range(max_length):
        for group in grouped_seed_episodes:
            if episode_index < len(group):
                seed_episodes.append(group[episode_index])
    return seed_episodes


def _generate_training_rows(
    datasets: list[str],
    failure_modes: list[str],
    episodes_per_setting: int,
    seed: int,
    normalized_inputs: list[Path] | None = None,
    *,
    include_support_perturbations: bool,
    include_multiple_checkpoints: bool,
    balance_actions: bool,
    clean_ratio: float | None,
    min_rows_per_reason_label: int | None,
) -> list[dict[str, Any]]:
    training_rows: list[dict[str, Any]] = []
    counter = 0
    seed_episodes = _load_seed_episodes_from_paths(normalized_inputs or [])
    use_normalized_inputs = bool(seed_episodes)
    if use_normalized_inputs:
        for failure_mode in failure_modes:
            for _ in range(episodes_per_setting):
                _, seed_episode = seed_episodes[counter % len(seed_episodes)]
                episode, rows = simulate_episode(
                    seed=seed + counter,
                    failure_mode=failure_mode,
                    seed_episode=seed_episode,
                )
                training_rows.extend(
                    _augment_episode_rows(
                        episode,
                        rows,
                        include_support_perturbations=include_support_perturbations,
                        include_multiple_checkpoints=include_multiple_checkpoints,
                    )
                )
                counter += 1
    else:
        for dataset_name in datasets:
            for failure_mode in failure_modes:
                for _ in range(episodes_per_setting):
                    episode, rows = simulate_episode(
                        dataset_name=dataset_name,
                        seed=seed + counter,
                        failure_mode=failure_mode,
                    )
                    training_rows.extend(
                        _augment_episode_rows(
                            episode,
                            rows,
                            include_support_perturbations=include_support_perturbations,
                            include_multiple_checkpoints=include_multiple_checkpoints,
                        )
                    )
                    counter += 1
    training_rows = _apply_clean_ratio(training_rows, clean_ratio)
    if balance_actions:
        training_rows = _balance_rows_by_reason_label(
            training_rows,
            min_rows_per_reason_label=min_rows_per_reason_label,
        )
    return training_rows


def _split_training_rows(
    row_dicts: list[dict],
    *,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1")

    train_rows, remainder = split_records(row_dicts, train_ratio=train_ratio, seed=seed)
    if not remainder:
        return train_rows, [], []
    adjusted_val_ratio = val_ratio / (1.0 - train_ratio)
    val_rows, test_rows = split_records(remainder, train_ratio=adjusted_val_ratio, seed=seed + 1)
    return train_rows, val_rows, test_rows


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    normalized_input_paths = _resolve_normalized_input_paths(args.normalized_input, args.normalized_dir)

    training_rows = _generate_training_rows(
        datasets=args.datasets,
        failure_modes=args.failure_modes,
        episodes_per_setting=args.episodes_per_setting,
        seed=args.seed,
        normalized_inputs=normalized_input_paths,
        include_support_perturbations=args.include_support_perturbations,
        include_multiple_checkpoints=args.include_multiple_checkpoints,
        balance_actions=args.balance_actions,
        clean_ratio=args.clean_ratio,
        min_rows_per_reason_label=args.min_rows_per_reason_label,
    )

    payload: dict[str, Any] = {
        "datasets": args.datasets,
        "failure_modes": args.failure_modes,
        "episodes_per_setting": args.episodes_per_setting,
        "seed": args.seed,
        "generated_rows": len(training_rows),
        "balance_actions": args.balance_actions,
        "include_support_perturbations": args.include_support_perturbations,
        "include_multiple_checkpoints": args.include_multiple_checkpoints,
        "normalized_inputs": [str(path) for path in normalized_input_paths],
    }

    label_distribution = compute_label_distribution(training_rows)
    if args.output_label_distribution:
        if args.output_label_distribution != "-":
            distribution_path = Path(args.output_label_distribution)
            distribution_path.parent.mkdir(parents=True, exist_ok=True)
            distribution_path.write_text(json.dumps(label_distribution, indent=2, sort_keys=True), encoding="utf-8")
            payload["label_distribution_path"] = str(distribution_path)
        payload["label_distribution"] = label_distribution

    if args.split:
        train_rows, val_rows, test_rows = _split_training_rows(
            training_rows,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        stem = args.output.stem
        suffix = args.output.suffix or ".jsonl"
        parent = args.output.parent
        train_path = parent / f"{stem}_train{suffix}"
        val_path = parent / f"{stem}_val{suffix}"
        test_path = parent / f"{stem}_test{suffix}"
        write_jsonl(train_path, train_rows)
        write_jsonl(val_path, val_rows)
        write_jsonl(test_path, test_rows)
        payload["split"] = True
        payload["train_rows"] = len(train_rows)
        payload["val_rows"] = len(val_rows)
        payload["test_rows"] = len(test_rows)
        payload["output_paths"] = {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
        }
    else:
        write_jsonl(args.output, training_rows)
        payload["split"] = False
        payload["output_path"] = str(args.output)

    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
