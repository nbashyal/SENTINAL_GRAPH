from sentinel_graph.schemas import Claim, ClaimDisposition, DatasetSource, Episode, Event, EventType, Evidence


def test_enum_values_serialize_as_strings():
    evidence = Evidence(
        evidence_id="ep-1:evidence:0",
        text="Evidence text",
        dataset_source=DatasetSource.SCIFACT,
    )

    assert DatasetSource.SCIFACT.value == "scifact"
    assert ClaimDisposition.UNCERTAIN.value == "uncertain"
    assert EventType.CLAIM_PROPOSAL.value == "claim_proposal"
    assert evidence.to_dict()["dataset_source"] == "scifact"


def test_full_episode_serialization_with_nested_objects():
    claim = Claim(
        claim_id="ep-1:claim:0",
        text="Aspirin has anti-inflammatory effects.",
        support_score=0.91,
        disposition=ClaimDisposition.SUPPORTED,
        evidence_ids=["ep-1:evidence:0"],
    )
    evidence = Evidence(
        evidence_id="ep-1:evidence:0",
        text="Aspirin inhibits cyclooxygenase activity.",
        dataset_source=DatasetSource.SCIFACT,
    )
    events = [
        Event(
            event_id="ep-1:event:0",
            event_type=EventType.TASK_DECOMPOSITION,
            episode_id="ep-1",
            turn=0,
        ),
        Event(
            event_id="ep-1:event:1",
            event_type=EventType.CLAIM_PROPOSAL,
            episode_id="ep-1",
            turn=1,
            claim_id="ep-1:claim:0",
        ),
        Event(
            event_id="ep-1:event:2",
            event_type=EventType.EVIDENCE_ADDITION,
            episode_id="ep-1",
            turn=2,
            claim_id="ep-1:claim:0",
            evidence_id="ep-1:evidence:0",
            evidence_novelty=0.84,
        ),
    ]
    episode = Episode(
        episode_id="ep-1",
        query="Does aspirin reduce inflammation?",
        domain="biomedical",
        dataset_source=DatasetSource.SCIFACT,
        claim_nodes=[claim],
        evidence_nodes=[evidence],
        events=events,
    )

    serialized = episode.to_dict()

    assert serialized["dataset_source"] == "scifact"
    assert serialized["claim_nodes"][0]["support_score"] == 0.91
    assert serialized["claim_nodes"][0]["disposition"] == "supported"
    assert serialized["evidence_nodes"][0]["dataset_source"] == "scifact"
    assert serialized["events"][2]["event_type"] == "evidence_addition"
    assert serialized["events"][2]["evidence_novelty"] == 0.84
