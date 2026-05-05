import pytest

from sentinel_graph.datasets import (
    load_fixture_episodes,
    load_fixture_records,
    load_normalized_episodes,
    load_normalized_records,
    map_fixture_record_to_episode,
    split_records,
)


def test_scifact_fixture_loading_and_split_are_deterministic():
    records = load_fixture_records("scifact")
    train_a, test_a = split_records(records, seed=3)
    train_b, test_b = split_records(records, seed=3)

    assert len(records) >= 2
    assert train_a == train_b
    assert test_a == test_b


def test_load_scifact_fixture_episodes_maps_shared_schema():
    episodes = load_fixture_episodes("scifact")
    episode = episodes[0]

    assert episode.dataset_source.value == "scifact"
    assert episode.claim_nodes[0].claim_id == "scifact-1:claim:0"
    assert episode.claim_nodes[0].support_score == 0.91
    assert episode.claim_nodes[0].disposition.value == "supported"
    assert episode.evidence_nodes[0].evidence_id == "scifact-1:evidence:0"
    assert episode.events[0].event_id == "scifact-1:event:0"
    assert episode.events[0].event_type.value == "task_decomposition"
    assert episode.events[2].event_type.value == "evidence_addition"
    assert episode.events[2].evidence_novelty == 0.84


def test_load_pubmedqa_fixture_episodes_maps_disputed_claim():
    episodes = load_fixture_episodes("pubmedqa")
    episode = episodes[1]

    assert episode.dataset_source.value == "pubmedqa"
    assert episode.claim_nodes[0].claim_id == "pubmedqa-2:claim:0"
    assert episode.claim_nodes[0].support_score == 0.18
    assert episode.claim_nodes[0].disposition.value == "disputed"
    assert episode.evidence_nodes[0].evidence_id == "pubmedqa-2:evidence:0"
    assert episode.events[2].event_id == "pubmedqa-2:event:2"
    assert episode.events[2].evidence_novelty == 0.67


def test_unsupported_dataset_source_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported dataset fixture"):
        load_fixture_episodes("unknown")


def test_missing_required_fixture_field_raises_value_error():
    invalid_record = {
        "id": "bad-1",
        "query": "Incomplete record",
        "claim": "Missing evidence and metadata.",
        "evidence": ["Placeholder evidence"],
        "support_strength": 0.5,
        "novelty_score": 0.4,
        "domain": "biomedical",
    }

    with pytest.raises(ValueError, match="missing required fields: disputed"):
        map_fixture_record_to_episode(invalid_record, "scifact")


def test_load_normalized_scifact_records_and_episode_mapping(tmp_path):
    path = tmp_path / "scifact_normalized.jsonl"
    path.write_text(
        '{"id":"scifact-train-1","query":"What evidence supports or refutes the claim: Claim A?","claim":"Claim A","evidence":["Evidence A"],"support_strength":0.9,"novelty_score":0.8,"disputed":false,"domain":"scientific_literature","dataset_source":"scifact","provenance":{"source_split":"train","original_claim_id":1}}\n',
        encoding="utf-8",
    )

    records = load_normalized_records(path)
    episodes = load_normalized_episodes(path)

    assert records[0]["dataset_source"] == "scifact"
    assert episodes[0].dataset_source.value == "scifact"
    assert episodes[0].claim_nodes[0].disposition.value == "supported"
    assert episodes[0].seed_provenance["source_split"] == "train"


def test_load_normalized_pubmedqa_records_and_episode_mapping(tmp_path):
    path = tmp_path / "pubmedqa_normalized.jsonl"
    path.write_text(
        '{"id":"pubmedqa-1","query":"Question?","claim":"Claim B","evidence":["Context B"],"support_strength":0.55,"novelty_score":0.6,"disputed":true,"domain":"biomedicine","dataset_source":"pubmedqa","provenance":{"original_id":"1","answer":"maybe"}}\n',
        encoding="utf-8",
    )

    records = load_normalized_records(path)
    episodes = load_normalized_episodes(path)

    assert records[0]["dataset_source"] == "pubmedqa"
    assert episodes[0].dataset_source.value == "pubmedqa"
    assert episodes[0].claim_nodes[0].disposition.value == "disputed"
    assert episodes[0].seed_provenance["answer"] == "maybe"
