"""Core schemas for the SENTINEL-GRAPH V1 scaffold."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any


def _serialize(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {
            field_info.name: _serialize(getattr(value, field_info.name))
            for field_info in fields(value)
        }
    if isinstance(value, list):
        return [_serialize(item) for item in value]
    if isinstance(value, dict):
        return {key: _serialize(item) for key, item in value.items()}
    return value


class Serializable:
    def to_dict(self) -> dict[str, Any]:
        return _serialize(self)


class DatasetSource(str, Enum):
    SCIFACT = "scifact"
    PUBMEDQA = "pubmedqa"


class ClaimDisposition(str, Enum):
    SUPPORTED = "supported"
    DISPUTED = "disputed"
    UNCERTAIN = "uncertain"


class EventType(str, Enum):
    TASK_DECOMPOSITION = "task_decomposition"
    CLAIM_PROPOSAL = "claim_proposal"
    EVIDENCE_ADDITION = "evidence_addition"


@dataclass
class Evidence(Serializable):
    evidence_id: str
    text: str
    dataset_source: DatasetSource
    relation: str = "supports"


@dataclass
class Claim(Serializable):
    claim_id: str
    text: str
    support_score: float
    disposition: ClaimDisposition
    evidence_ids: list[str] = field(default_factory=list)


@dataclass
class Event(Serializable):
    event_id: str
    event_type: EventType
    episode_id: str
    turn: int
    claim_id: str | None = None
    evidence_id: str | None = None
    evidence_novelty: float | None = None


@dataclass
class Episode(Serializable):
    episode_id: str
    query: str
    domain: str
    dataset_source: DatasetSource
    failure_mode: str = "clean"
    claim_nodes: list[Claim] = field(default_factory=list)
    evidence_nodes: list[Evidence] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)


@dataclass
class ControllerState(Serializable):
    episode_id: str
    turn: int
    dataset_source: str
    domain: str
    failure_mode: str
    support_strength: float
    evidence_count: int
    novelty_score: float
    disputed: bool
    memory_write_requested: bool
    repeated_loop_count: int
    dominant_agent: str | None = None


@dataclass
class OracleAction(Serializable):
    claim_routing: str
    memory_gate: str
    influence_update: str
    edge_updates: list[str]
    liveness_action: str
    reason_label: str


@dataclass
class TrainingRow(Serializable):
    input: dict[str, Any]
    target: dict[str, Any]
    metadata: dict[str, Any]

