from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "setup_raw_datasets.py"
SPEC = importlib.util.spec_from_file_location("setup_raw_datasets", SCRIPT_PATH)
assert SPEC is not None
assert SPEC.loader is not None
setup_raw_datasets = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = setup_raw_datasets
SPEC.loader.exec_module(setup_raw_datasets)


def test_detect_likely_files_for_scifact_and_pubmedqa(tmp_path):
    scifact_dir = tmp_path / "scifact"
    scifact_dir.mkdir()
    (scifact_dir / "claims_train.jsonl").write_text("{}", encoding="utf-8")
    (scifact_dir / "corpus.jsonl").write_text("{}", encoding="utf-8")

    pubmedqa_dir = tmp_path / "pubmedqa" / "data"
    pubmedqa_dir.mkdir(parents=True)
    (pubmedqa_dir / "ori_pqal.json").write_text("{}", encoding="utf-8")
    (pubmedqa_dir / "test_ground_truth.json").write_text("{}", encoding="utf-8")

    scifact_matches = setup_raw_datasets.detect_likely_files("scifact", scifact_dir)
    pubmedqa_matches = setup_raw_datasets.detect_likely_files("pubmedqa", tmp_path / "pubmedqa")

    assert [path.name for path in scifact_matches] == ["corpus.jsonl", "claims_train.jsonl"]
    assert [path.name for path in pubmedqa_matches] == ["ori_pqal.json", "test_ground_truth.json"]


def test_setup_dataset_skips_existing_nonempty_directory_without_force(tmp_path):
    config = setup_raw_datasets.DATASET_CONFIGS["scifact"]
    raw_root = tmp_path / "raw"
    target_dir = raw_root / config.target_dirname
    target_dir.mkdir(parents=True)
    (target_dir / "existing.txt").write_text("keep", encoding="utf-8")

    called = {"fetch": False}

    def fake_fetcher(url: str, destination: Path) -> None:
        called["fetch"] = True

    output_dir, changed = setup_raw_datasets.setup_dataset(
        config,
        raw_data_root=raw_root,
        force=False,
        tarball_fetcher=fake_fetcher,
    )

    assert output_dir == target_dir
    assert changed is False
    assert called["fetch"] is False
    assert (target_dir / "existing.txt").read_text(encoding="utf-8") == "keep"


def test_setup_dataset_force_refreshes_existing_directory(tmp_path):
    config = setup_raw_datasets.DATASET_CONFIGS["pubmedqa"]
    raw_root = tmp_path / "raw"
    target_dir = raw_root / config.target_dirname
    target_dir.mkdir(parents=True)
    (target_dir / "stale.txt").write_text("old", encoding="utf-8")

    called = {"clone": False}

    def fake_cloner(url: str, destination: Path) -> None:
        called["clone"] = True
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "README.md").write_text("fresh", encoding="utf-8")

    output_dir, changed = setup_raw_datasets.setup_dataset(
        config,
        raw_data_root=raw_root,
        force=True,
        git_cloner=fake_cloner,
    )

    assert output_dir == target_dir
    assert changed is True
    assert called["clone"] is True
    assert not (target_dir / "stale.txt").exists()
    assert (target_dir / "README.md").read_text(encoding="utf-8") == "fresh"
