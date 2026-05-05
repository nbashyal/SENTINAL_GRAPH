from sentinel_graph.export import (
    export_simulation_artifacts,
    read_jsonl,
    write_feature_rows_jsonl,
    write_jsonl,
)
from sentinel_graph.simulator import simulate_episode


def test_export_round_trip(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [{"episode_id": "ep-1", "value": 1}]
    write_jsonl(path, rows)

    assert read_jsonl(path) == rows


def test_export_simulation_artifacts_writes_episode_training_and_feature_jsonl(tmp_path):
    episode, training_rows = simulate_episode(dataset_name="scifact", seed=1, failure_mode="clean")

    paths = export_simulation_artifacts(tmp_path, episodes=[episode], training_rows=training_rows)

    assert paths["episodes"].exists()
    assert paths["training_rows"].exists()
    assert paths["feature_rows"].exists()
    feature_rows = read_jsonl(paths["feature_rows"])
    assert feature_rows[0]["episode_id"] == getattr(episode, "base_episode_id", episode.episode_id)
    assert feature_rows[0]["trajectory_id"] == episode.episode_id
    assert "target_claim_routing" in feature_rows[0]


def test_write_feature_rows_jsonl_flattens_training_rows(tmp_path):
    _, training_rows = simulate_episode(dataset_name="scifact", seed=1, failure_mode="clean")
    path = tmp_path / "feature_rows.jsonl"

    write_feature_rows_jsonl(path, training_rows)

    rows = read_jsonl(path)
    assert rows[0]["failure_mode"] == "clean"
    assert "target_memory_gate" in rows[0]
