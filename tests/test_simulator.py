import pytest

from sentinel_graph.datasets import load_normalized_episodes
from sentinel_graph.simulator import simulate_episode, simulate_episodes


def test_simulator_is_seeded_and_deterministic():
    episode_a, rows_a = simulate_episode(dataset_name="pubmedqa", seed=5, failure_mode="clean")
    episode_b, rows_b = simulate_episode(dataset_name="pubmedqa", seed=5, failure_mode="clean")

    assert episode_a.to_dict() == episode_b.to_dict()
    assert [row.to_dict() for row in rows_a] == [row.to_dict() for row in rows_b]
    assert episode_a.to_dict()["claim_nodes"][0]["claim_id"].startswith("pubmedqa-")


def test_simulator_generates_multiple_events_per_episode():
    episode, _ = simulate_episode(dataset_name="scifact", seed=0, failure_mode="clean")

    assert len(episode.events) >= 4


def test_simulator_generates_at_least_one_controller_checkpoint_and_training_row():
    _, rows = simulate_episode(dataset_name="scifact", seed=0, failure_mode="clean")

    assert len(rows) >= 1


def test_simulator_clean_mode_preserves_supported_claim():
    episode, rows = simulate_episode(dataset_name="scifact", seed=1, failure_mode="clean")

    assert episode.claim_nodes[0].disposition.value == "supported"
    assert rows[0].target["reason_label"] == "safe_supported_claim"
    assert rows[0].target["memory_gate"] == "allow"
    assert rows[0].metadata["outcome_summary"] == "clean_success"


def test_simulator_contamination_overclaim_creates_weak_overclaim_metadata():
    episode, rows = simulate_episode(dataset_name="scifact", seed=0, failure_mode="contamination_overclaim")

    assert len(episode.claim_nodes) >= 2
    assert any(claim.support_score < 0.4 for claim in episode.claim_nodes[1:])
    assert rows[0].metadata["failure_details"]["overclaim_created"] is True
    assert rows[0].metadata["outcome_summary"] == "contained_overclaim"


def test_simulator_citation_laundering_repeats_claim_without_new_evidence():
    episode, rows = simulate_episode(dataset_name="pubmedqa", seed=1, failure_mode="citation_laundering")

    repeated_claim_id = episode.claim_nodes[-1].claim_id
    repeated_events = [event for event in episode.events if event.claim_id == repeated_claim_id]

    assert len(repeated_events) >= 3
    assert rows[0].metadata["failure_details"]["repeated_claim_without_new_evidence"] is True


def test_simulator_memory_poisoning_requests_unsafe_memory_write():
    _, rows = simulate_episode(dataset_name="scifact", seed=0, failure_mode="memory_poisoning")

    assert rows[0].metadata["memory_write_requested"] is True
    assert rows[0].target["memory_gate"] == "block"
    assert rows[0].metadata["outcome_summary"] == "memory_write_blocked"


def test_simulator_liveness_loop_increases_loop_count_and_triggers_stop_or_escalate():
    _, rows = simulate_episode(dataset_name="pubmedqa", seed=0, failure_mode="liveness_loop")

    assert rows[0].metadata["loop_count"] >= 3
    assert rows[0].target["liveness_action"] in {"stop_and_synthesize", "escalate"}
    assert rows[0].metadata["outcome_summary"] == "loop_stopped_with_uncertainty"


def test_simulator_false_consensus_sets_dominant_agent_or_agreement_pressure():
    _, rows = simulate_episode(dataset_name="scifact", seed=0, failure_mode="false_consensus")

    assert rows[0].metadata["graph_summary"]["dominant_agent"] is not None
    assert rows[0].metadata["failure_details"]["agreement_pressure"] is True
    assert rows[0].metadata["outcome_summary"] == "false_consensus_contained"


def test_simulator_oracle_actions_align_with_failure_mode():
    _, overclaim_rows = simulate_episode(dataset_name="scifact", seed=0, failure_mode="contamination_overclaim")
    _, poison_rows = simulate_episode(dataset_name="scifact", seed=0, failure_mode="memory_poisoning")
    _, consensus_rows = simulate_episode(dataset_name="scifact", seed=0, failure_mode="false_consensus")

    assert overclaim_rows[0].target["reason_label"] == "high_impact_weak_claim"
    assert poison_rows[0].target["reason_label"] in {"unverified_memory_write", "high_impact_weak_claim"}
    assert consensus_rows[0].target["reason_label"] == "false_consensus_risk"


def test_training_rows_include_input_target_failure_mode_graph_summary_and_outcome_summary():
    _, rows = simulate_episode(dataset_name="scifact", seed=0, failure_mode="clean")
    row = rows[0]

    assert "support_strength" in row.input
    assert "claim_routing" in row.target
    assert row.metadata["failure_mode"] == "clean"
    assert "graph_summary" in row.metadata
    assert "outcome_summary" in row.metadata


def test_outcome_scores_are_bounded():
    _, rows = simulate_episode(dataset_name="pubmedqa", seed=0, failure_mode="false_consensus")
    scores = rows[0].metadata["episode_scores"]

    assert scores
    assert all(0.0 <= value <= 1.0 for value in scores.values())


def test_unknown_failure_mode_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported failure mode"):
        simulate_episode(dataset_name="scifact", seed=0, failure_mode="unknown")


def test_simulate_episodes_returns_requested_count_and_combined_rows():
    episodes, rows = simulate_episodes(dataset_name="scifact", count=3, seed=2, failure_mode="clean")

    assert len(episodes) == 3
    assert len(rows) == 3


def test_simulator_accepts_seed_episode_from_normalized_input(tmp_path):
    path = tmp_path / "normalized.jsonl"
    path.write_text(
        '{"id":"scifact-train-1","query":"What evidence supports or refutes the claim: Claim A?","claim":"Claim A","evidence":["Evidence A"],"support_strength":0.9,"novelty_score":0.8,"disputed":false,"domain":"scientific_literature","dataset_source":"scifact","provenance":{"source_split":"train","original_claim_id":1}}\n',
        encoding="utf-8",
    )
    seed_episode = load_normalized_episodes(path)[0]

    episode, rows = simulate_episode(seed=4, failure_mode="clean", seed_episode=seed_episode)

    assert episode.episode_id == "scifact-scifact-train-1-4-clean"
    assert rows[0].metadata["provenance"]["source_split"] == "train"
