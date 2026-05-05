#!/usr/bin/env python3
"""Public wrapper for the aligned topology closed-loop benchmark."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET = REPO_ROOT / "scripts" / "run_v5_topology_closed_loop.py"


def _load_target():
    spec = spec_from_file_location("run_v5_topology_closed_loop_script", str(TARGET))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load target script at {TARGET}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    args = list(argv or [])
    if "--output-dir" not in args:
        args.extend(["--output-dir", "results/topology_closed_loop"])
    if "--include-v5-1-models" not in args and "--include-v5-baseline-mlp" not in args:
        args.append("--include-v5-1-models")
    return int(_load_target().main(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
