#!/usr/bin/env python3
"""Public wrapper for the validated aligned topology-row builder."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET = REPO_ROOT / "scripts" / "build_v5_1_topology_rows.py"


def _load_target():
    spec = spec_from_file_location("build_v5_1_topology_rows_script", str(TARGET))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load target script at {TARGET}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    args = list(argv or [])
    if "--output" not in args:
        args.extend(["--output", "data/topology_rows_aligned.jsonl"])
    return int(_load_target().main(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
