from __future__ import annotations

from sentinel_graph.modeling.splits import (
    apply_split_manifest,
    group_id_for_row,
    make_heldout_dataset_split,
    make_heldout_failure_mode_split,
    make_iid_episode_split,
    read_split_manifest,
    summarize_split,
    write_split_manifest,
)


def _sample_rows() -> list[dict]:
    rows: list[dict] = []
    specs = [
        ("ep-sci-clean-1", "scifact", "clean", 2),
        ("ep-sci-clean-2", "scifact", "clean", 1),
        ("ep-sci-poison-1", "scifact", "memory_poisoning", 3),
        ("ep-sci-consensus-1", "scifact", "false_consensus", 2),
        ("ep-pub-clean-1", "pubmedqa", "clean", 2),
        ("ep-pub-loop-1", "pubmedqa", "liveness_loop", 2),
        ("ep-pub-launder-1", "pubmedqa", "citation_laundering", 1),
    ]
    for episode_id, dataset_source, failure_mode, row_count in specs:
        for turn in range(row_count):
            rows.append(
                {
                    "input": {"support_strength": 0.5 + 0.01 * turn},
                    "target": {"reason_label": "default_conservative"},
                    "metadata": {
                        "episode_id": episode_id,
                        "trajectory_id": f"{episode_id}:traj",
                        "dataset_source": dataset_source,
                        "failure_mode": failure_mode,
                        "turn": turn,
                    },
                }
            )
    return rows


def test_iid_split_is_deterministic():
    rows = _sample_rows()

    split_a = make_iid_episode_split(rows, seed=42)
    split_b = make_iid_episode_split(rows, seed=42)

    assert split_a == split_b


def test_iid_split_has_no_episode_leakage():
    rows = _sample_rows()
    split = make_iid_episode_split(rows, seed=7)

    train_ids = set(split["splits"]["train"]["group_ids"])
    val_ids = set(split["splits"]["val"]["group_ids"])
    test_ids = set(split["splits"]["test"]["group_ids"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_heldout_dataset_split_separates_dataset_source_correctly():
    rows = _sample_rows()
    split = make_heldout_dataset_split(rows, train_dataset="scifact", test_dataset="pubmedqa", seed=3)

    assert split["summary"]["train"]["dataset_source_distribution"] == {"scifact": 3}
    assert split["summary"]["val"]["dataset_source_distribution"] == {"scifact": 1}
    assert split["summary"]["test"]["dataset_source_distribution"] == {"pubmedqa": 3}


def test_heldout_failure_mode_split_separates_failure_modes_correctly():
    rows = _sample_rows()
    split = make_heldout_failure_mode_split(
        rows,
        train_failure_modes=["clean", "memory_poisoning", "citation_laundering"],
        test_failure_modes=["false_consensus", "liveness_loop"],
        seed=5,
    )

    train_and_val_modes = {
        *split["summary"]["train"]["failure_mode_distribution"].keys(),
        *split["summary"]["val"]["failure_mode_distribution"].keys(),
    }
    test_modes = set(split["summary"]["test"]["failure_mode_distribution"])

    assert train_and_val_modes <= {"clean", "memory_poisoning", "citation_laundering"}
    assert test_modes == {"false_consensus", "liveness_loop"}


def test_applying_manifest_returns_expected_row_sets(tmp_path):
    rows = _sample_rows()
    split = make_iid_episode_split(rows, seed=9)
    manifest_path = write_split_manifest(tmp_path / "split_manifest.json", split)
    manifest = read_split_manifest(manifest_path)
    applied = apply_split_manifest(rows, manifest)

    train_episode_ids = {group_id_for_row(row) for row in applied["train"]}
    val_episode_ids = {group_id_for_row(row) for row in applied["val"]}
    test_episode_ids = {group_id_for_row(row) for row in applied["test"]}

    assert train_episode_ids == set(manifest["splits"]["train"]["group_ids"])
    assert val_episode_ids == set(manifest["splits"]["val"]["group_ids"])
    assert test_episode_ids == set(manifest["splits"]["test"]["group_ids"])


def test_summary_counts_are_correct():
    rows = _sample_rows()
    split = make_iid_episode_split(rows, seed=1)
    summary = summarize_split(rows, split)

    total_episode_count = (
        summary["train"]["episode_count"]
        + summary["val"]["episode_count"]
        + summary["test"]["episode_count"]
    )
    total_row_count = (
        summary["train"]["row_count"]
        + summary["val"]["row_count"]
        + summary["test"]["row_count"]
    )

    assert total_episode_count == summary["all"]["episode_count"] == 7
    assert total_row_count == summary["all"]["row_count"] == len(rows)
    assert summary == split["summary"]


def test_apply_manifest_raises_on_missing_episode():
    rows = _sample_rows()
    split = make_iid_episode_split(rows, seed=11)
    split["splits"]["train"]["group_ids"].append("missing-episode")

    try:
        apply_split_manifest(rows, split)
    except ValueError as exc:
        assert "not found in rows" in str(exc)
    else:
        raise AssertionError("Expected ValueError for missing episode")


def test_old_rows_without_trajectory_id_still_group_by_episode_id():
    rows = [
        {
            "input": {"support_strength": 0.1},
            "target": {"reason_label": "default_conservative"},
            "metadata": {"episode_id": "ep-legacy-a", "dataset_source": "scifact", "failure_mode": "clean"},
        },
        {
            "input": {"support_strength": 0.2},
            "target": {"reason_label": "default_conservative"},
            "metadata": {"episode_id": "ep-legacy-b", "dataset_source": "scifact", "failure_mode": "clean"},
        },
        {
            "input": {"support_strength": 0.3},
            "target": {"reason_label": "default_conservative"},
            "metadata": {"episode_id": "ep-legacy-c", "dataset_source": "scifact", "failure_mode": "clean"},
        },
    ]
    split = make_iid_episode_split(rows, seed=1)

    grouped_ids = (
        split["splits"]["train"]["group_ids"]
        + split["splits"]["val"]["group_ids"]
        + split["splits"]["test"]["group_ids"]
    )
    assert set(grouped_ids) == {"ep-legacy-a", "ep-legacy-b", "ep-legacy-c"}
