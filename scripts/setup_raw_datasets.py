#!/usr/bin/env python3
"""Developer helper for fetching raw V2 datasets into local storage.

This script is intentionally separate from runtime simulator and training code.
It downloads or clones raw dataset artifacts into ``data/raw/`` so later
normalization steps can operate entirely on local files.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.request import urlretrieve


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_ROOT = REPO_ROOT / "data" / "raw"


@dataclass(frozen=True)
class DatasetSetupConfig:
    name: str
    target_dirname: str
    description: str
    setup_kind: str
    source: str


DATASET_CONFIGS = {
    "scifact": DatasetSetupConfig(
        name="scifact",
        target_dirname="scifact",
        description="SciFact raw claims and evidence corpus",
        setup_kind="tarball",
        source="https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
    ),
    "pubmedqa": DatasetSetupConfig(
        name="pubmedqa",
        target_dirname="pubmedqa",
        description="PubMedQA official repository with raw JSON data",
        setup_kind="git",
        source="https://github.com/pubmedqa/pubmedqa.git",
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="setup_raw_datasets")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASET_CONFIGS),
        choices=sorted(DATASET_CONFIGS),
        help="Datasets to fetch into data/raw/",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch dataset even if the target directory already exists",
    )
    return parser


def ensure_clean_target(target_dir: Path, *, force: bool) -> bool:
    if not target_dir.exists():
        return True
    if not any(target_dir.iterdir()):
        return True
    if not force:
        print(f"[skip] {target_dir} already exists and is not empty. Use --force to refresh it.")
        return False
    shutil.rmtree(target_dir)
    return True


def _download_and_extract_tarball(url: str, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sentinel-graph-raw-") as temp_dir:
        archive_path = Path(temp_dir) / "dataset.tar.gz"
        print(f"[download] {url}")
        urlretrieve(url, archive_path)
        print(f"[extract] {archive_path} -> {target_dir}")
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(target_dir)


def _clone_git_repo(url: str, target_dir: Path) -> None:
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[clone] {url} -> {target_dir}")
    subprocess.run(
        ["git", "clone", "--depth", "1", url, str(target_dir)],
        check=True,
    )


def detect_likely_files(dataset_name: str, target_dir: Path) -> list[Path]:
    patterns_by_dataset = {
        "scifact": [
            "corpus.jsonl",
            "claims_train.jsonl",
            "claims_dev.jsonl",
            "claims_test.jsonl",
        ],
        "pubmedqa": [
            "ori_pqal.json",
            "ori_pqaa.json",
            "ori_pqau.json",
            "test_ground_truth.json",
        ],
    }
    patterns = patterns_by_dataset.get(dataset_name, [])
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(sorted(target_dir.rglob(pattern)))
    return matches


def _print_likely_files(dataset_name: str, target_dir: Path) -> None:
    matches = detect_likely_files(dataset_name, target_dir)
    if matches:
        print(f"[files] {dataset_name}")
        for match in matches:
            print(f"  - {match.relative_to(REPO_ROOT)}")
        return
    print(f"[files] {dataset_name}: no expected files detected yet in {target_dir.relative_to(REPO_ROOT)}")


def _print_next_steps(selected_datasets: list[str]) -> None:
    print("")
    print("Next normalization step suggestions:")
    for dataset_name in selected_datasets:
        source_dir = RAW_DATA_ROOT / dataset_name
        output_path = REPO_ROOT / "data" / "normalized" / f"{dataset_name}.jsonl"
        print(
            "  "
            f"python scripts/normalize_raw_datasets.py --dataset {dataset_name} "
            f"--input-dir {source_dir} --output {output_path}"
        )


def setup_dataset(
    config: DatasetSetupConfig,
    *,
    raw_data_root: Path,
    force: bool,
    tarball_fetcher: Callable[[str, Path], None] | None = None,
    git_cloner: Callable[[str, Path], None] | None = None,
) -> tuple[Path, bool]:
    target_dir = raw_data_root / config.target_dirname
    if not ensure_clean_target(target_dir, force=force):
        return target_dir, False

    tarball_fetcher = tarball_fetcher or _download_and_extract_tarball
    git_cloner = git_cloner or _clone_git_repo

    if config.setup_kind == "tarball":
        tarball_fetcher(config.source, target_dir)
    elif config.setup_kind == "git":
        git_cloner(config.source, target_dir)
    else:
        raise ValueError(f"Unsupported setup kind: {config.setup_kind}")

    return target_dir, True


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    RAW_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    fetched_datasets: list[str] = []

    for dataset_name in args.datasets:
        config = DATASET_CONFIGS[dataset_name]
        print(f"[setup] {dataset_name}: {config.description}")
        target_dir, changed = setup_dataset(config, raw_data_root=RAW_DATA_ROOT, force=args.force)
        _print_likely_files(dataset_name, target_dir)
        if changed:
            fetched_datasets.append(dataset_name)

    _print_next_steps(args.datasets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
