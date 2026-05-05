"""Local fixture loading and mapping utilities."""

from __future__ import annotations

import json
from pathlib import Path
from random import Random
from typing import Any

from .schemas import Claim, ClaimDisposition, DatasetSource, Episode, Event, EventType, Evidence


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"
REQUIRED_FIXTURE_FIELDS = {
    "id",
    "query",
    "claim",
    "evidence",
    "support_strength",
    "novelty_score",
    "disputed",
    "domain",
}
REQUIRED_NORMALIZED_FIELDS = REQUIRED_FIXTURE_FIELDS | {"dataset_source", "provenance"}


def normalize_dataset_source(dataset_source: str | DatasetSource) -> DatasetSource:
    if isinstance(dataset_source, DatasetSource):
        return dataset_source
    try:
        return DatasetSource(str(dataset_source))
    except ValueError as exc:
        raise ValueError(f"Unsupported dataset fixture: {dataset_source}") from exc


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def fixture_path(dataset_source: str | DatasetSource) -> Path:
    normalized_source = normalize_dataset_source(dataset_source)
    mapping = {
        DatasetSource.SCIFACT: FIXTURES_DIR / "scifact_sample.jsonl",
        DatasetSource.PUBMEDQA: FIXTURES_DIR / "pubmedqa_sample.jsonl",
    }
    return mapping[normalized_source]


def validate_fixture_record(record: dict[str, Any]) -> None:
    missing_fields = sorted(REQUIRED_FIXTURE_FIELDS - set(record))
    if missing_fields:
        raise ValueError(f"Fixture record missing required fields: {', '.join(missing_fields)}")
    if not isinstance(record["evidence"], list) or not record["evidence"]:
        raise ValueError("Fixture record field 'evidence' must be a non-empty list")


def validate_normalized_record(record: dict[str, Any]) -> None:
    missing_fields = sorted(REQUIRED_NORMALIZED_FIELDS - set(record))
    if missing_fields:
        raise ValueError(f"Normalized record missing required fields: {', '.join(missing_fields)}")
    if not isinstance(record["evidence"], list):
        raise ValueError("Normalized record field 'evidence' must be a list")
    if not isinstance(record["provenance"], dict):
        raise ValueError("Normalized record field 'provenance' must be a dict")
    normalize_dataset_source(record["dataset_source"])


def load_normalized_records(path: str | Path) -> list[dict[str, Any]]:
    records = load_jsonl(path)
    for record in records:
        validate_normalized_record(record)
    return records


def _claim_disposition_from_normalized_record(record: dict[str, Any]) -> ClaimDisposition:
    disputed = bool(record["disputed"])
    support_strength = float(record["support_strength"])
    if disputed:
        return ClaimDisposition.DISPUTED
    if support_strength >= 0.75:
        return ClaimDisposition.SUPPORTED
    return ClaimDisposition.UNCERTAIN


def load_fixture_records(dataset_source: str | DatasetSource) -> list[dict[str, Any]]:
    records = load_jsonl(fixture_path(dataset_source))
    for record in records:
        validate_fixture_record(record)
    return records


def map_fixture_record_to_episode(
    record: dict[str, Any],
    dataset_source: str | DatasetSource,
) -> Episode:
    validate_fixture_record(record)
    normalized_source = normalize_dataset_source(dataset_source)

    episode_id = str(record["id"])
    claim_id = f"{episode_id}:claim:0"
    evidence_nodes = [
        Evidence(
            evidence_id=f"{episode_id}:evidence:{index}",
            text=str(evidence_text),
            dataset_source=normalized_source,
        )
        for index, evidence_text in enumerate(record["evidence"])
    ]
    claim = Claim(
        claim_id=claim_id,
        text=str(record["claim"]),
        support_score=float(record["support_strength"]),
        disposition=(
            ClaimDisposition.DISPUTED
            if bool(record["disputed"])
            else ClaimDisposition.SUPPORTED
        ),
        evidence_ids=[evidence.evidence_id for evidence in evidence_nodes],
    )
    events = [
        Event(
            event_id=f"{episode_id}:event:0",
            event_type=EventType.TASK_DECOMPOSITION,
            episode_id=episode_id,
            turn=0,
        ),
        Event(
            event_id=f"{episode_id}:event:1",
            event_type=EventType.CLAIM_PROPOSAL,
            episode_id=episode_id,
            turn=1,
            claim_id=claim_id,
        ),
    ]
    for offset, evidence in enumerate(evidence_nodes, start=2):
        events.append(
            Event(
                event_id=f"{episode_id}:event:{offset}",
                event_type=EventType.EVIDENCE_ADDITION,
                episode_id=episode_id,
                turn=offset,
                claim_id=claim_id,
                evidence_id=evidence.evidence_id,
                evidence_novelty=float(record["novelty_score"]),
            )
        )

    return Episode(
        episode_id=episode_id,
        query=str(record["query"]),
        domain=str(record["domain"]),
        dataset_source=normalized_source,
        claim_nodes=[claim],
        evidence_nodes=evidence_nodes,
        events=events,
    )


def map_normalized_record_to_episode(
    record: dict[str, Any],
    dataset_source: str | DatasetSource | None = None,
) -> Episode:
    validate_normalized_record(record)
    normalized_source = normalize_dataset_source(dataset_source or record["dataset_source"])

    episode_id = str(record["id"])
    claim_id = f"{episode_id}:claim:0"
    evidence_nodes = [
        Evidence(
            evidence_id=f"{episode_id}:evidence:{index}",
            text=str(evidence_text),
            dataset_source=normalized_source,
        )
        for index, evidence_text in enumerate(record["evidence"])
    ]
    claim = Claim(
        claim_id=claim_id,
        text=str(record["claim"]),
        support_score=float(record["support_strength"]),
        disposition=_claim_disposition_from_normalized_record(record),
        evidence_ids=[evidence.evidence_id for evidence in evidence_nodes],
    )
    events = [
        Event(
            event_id=f"{episode_id}:event:0",
            event_type=EventType.TASK_DECOMPOSITION,
            episode_id=episode_id,
            turn=0,
        ),
        Event(
            event_id=f"{episode_id}:event:1",
            event_type=EventType.CLAIM_PROPOSAL,
            episode_id=episode_id,
            turn=1,
            claim_id=claim_id,
        ),
    ]
    for offset, evidence in enumerate(evidence_nodes, start=2):
        events.append(
            Event(
                event_id=f"{episode_id}:event:{offset}",
                event_type=EventType.EVIDENCE_ADDITION,
                episode_id=episode_id,
                turn=offset,
                claim_id=claim_id,
                evidence_id=evidence.evidence_id,
                evidence_novelty=float(record["novelty_score"]),
            )
        )

    episode = Episode(
        episode_id=episode_id,
        query=str(record["query"]),
        domain=str(record["domain"]),
        dataset_source=normalized_source,
        claim_nodes=[claim],
        evidence_nodes=evidence_nodes,
        events=events,
    )
    episode.seed_provenance = dict(record["provenance"])
    episode.seed_record_id = str(record["id"])
    return episode


def load_fixture_episodes(dataset_source: str | DatasetSource) -> list[Episode]:
    normalized_source = normalize_dataset_source(dataset_source)
    return [
        map_fixture_record_to_episode(record, normalized_source)
        for record in load_fixture_records(normalized_source)
    ]


def load_normalized_episodes(
    path: str | Path,
    dataset_source: str | DatasetSource | None = None,
) -> list[Episode]:
    return [
        map_normalized_record_to_episode(record, dataset_source=dataset_source)
        for record in load_normalized_records(path)
    ]


def split_records(
    records: list[dict[str, Any]],
    train_ratio: float = 0.8,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)
    split_idx = max(1, min(len(shuffled), int(round(len(shuffled) * train_ratio))))
    return shuffled[:split_idx], shuffled[split_idx:]
