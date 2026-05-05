#!/usr/bin/env python3
"""Run an isolated runtime-threshold sweep for conservative edge-delta closed-loop control."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.closed_loop import DEFAULT_FAILURE_MODES  # noqa: E402
from sentinel_graph.runtime_safe_delta_closed_loop import (  # noqa: E402
    ConservativeEdgeDeltaConfig,
    build_runtime_input_audit,
    run_runtime_safe_delta_closed_loop,
)


REDUCED_SWEEP = [
    {"setting_id": "thr040_eta003_k4", "confidence_threshold": 0.40, "eta": 0.03, "max_edges_changed_per_step": 4},
    {"setting_id": "thr040_eta005_k4", "confidence_threshold": 0.40, "eta": 0.05, "max_edges_changed_per_step": 4},
    {"setting_id": "thr050_eta005_k4", "confidence_threshold": 0.50, "eta": 0.05, "max_edges_changed_per_step": 4},
    {"setting_id": "thr050_eta010_k4", "confidence_threshold": 0.50, "eta": 0.10, "max_edges_changed_per_step": 4},
    {"setting_id": "thr060_eta005_k4", "confidence_threshold": 0.60, "eta": 0.05, "max_edges_changed_per_step": 4},
    {"setting_id": "thr040_eta005_k2", "confidence_threshold": 0.40, "eta": 0.05, "max_edges_changed_per_step": 2},
    {"setting_id": "thr040_eta005_k6", "confidence_threshold": 0.40, "eta": 0.05, "max_edges_changed_per_step": 6},
]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _best_setting(
    sweep_rows: list[dict[str, Any]],
    *,
    controller_name: str,
    no_controller_accuracy: float,
) -> dict[str, Any]:
    controller_rows = [row for row in sweep_rows if row["controller_name"] == controller_name]
    if not controller_rows:
        return {}
    best_accuracy = max(controller_rows, key=lambda row: (float(row["final_answer_accuracy"]), -float(row["clipping_rate"])))
    safe_active_candidates = [
        row
        for row in controller_rows
        if float(row["fraction_applied_non_preserve_updates"]) > 0.0
        and int(float(row["normalization_failures"])) == 0
        and float(row["final_answer_accuracy"]) >= no_controller_accuracy
        and float(row["fraction_applied_non_preserve_updates"]) <= 0.25
    ]
    best_safe_active = max(
        safe_active_candidates,
        key=lambda row: (float(row["final_answer_accuracy"]), -float(row["clipping_rate"]), -float(row["fraction_applied_non_preserve_updates"])),
        default={},
    )
    conservative_active_candidates = [
        row for row in controller_rows if float(row["fraction_applied_non_preserve_updates"]) > 0.0 and int(float(row["normalization_failures"])) == 0
    ]
    most_conservative_active = min(
        conservative_active_candidates,
        key=lambda row: (float(row["fraction_applied_non_preserve_updates"]), float(row["mean_absolute_edge_delta"])),
        default={},
    )
    return {
        "best_accuracy_setting": best_accuracy,
        "best_safe_active_setting": best_safe_active,
        "most_conservative_active_setting": most_conservative_active,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_runtime_safe_delta_a_threshold_sweep")
    parser.add_argument("--output-dir", type=Path, default=Path("results/runtime_safe_delta_a_closed_loop_edge_threshold_sweep"))
    parser.add_argument("--failure-modes", nargs="*", default=list(DEFAULT_FAILURE_MODES))
    parser.add_argument("--max-episodes-per-dataset", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--delta-model-dir",
        type=Path,
        default=Path("results/runtime_safe_delta_a_training/calibrated_runs/edge_only_weighted_ce"),
    )
    parser.add_argument("--full-grid", action="store_true")
    return parser


def _expand_grid() -> list[dict[str, Any]]:
    rows = []
    for threshold in [0.40, 0.50, 0.60]:
        for eta in [0.03, 0.05, 0.10]:
            for topk in [2, 4, 6]:
                rows.append(
                    {
                        "setting_id": f"thr{int(threshold * 100):03d}_eta{int(eta * 1000):03d}_k{topk}",
                        "confidence_threshold": threshold,
                        "eta": eta,
                        "max_edges_changed_per_step": topk,
                    }
                )
    return rows


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = _expand_grid() if args.full_grid else list(REDUCED_SWEEP)

    audit = build_runtime_input_audit(
        model_dir=args.delta_model_dir,
        max_episodes_per_dataset=1,
        failure_modes=args.failure_modes,
    )
    (output_dir / "runtime_input_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    if not audit["all_features_runtime_safe"] or audit["number_of_runtime_graph_states_successfully_reconstructed"] == 0:
        (output_dir / "sweep_summary.json").write_text(
            json.dumps({"status": "blocked", "runtime_input_audit": audit}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return 0

    sweep_rows: list[dict[str, Any]] = []
    by_failure_rows: list[dict[str, Any]] = []
    update_rows: list[dict[str, Any]] = []
    safety_rows: list[dict[str, Any]] = []
    all_results: dict[str, Any] = {}

    for setting in settings:
        setting_id = setting["setting_id"]
        setting_output = output_dir / setting_id
        config = ConservativeEdgeDeltaConfig(
            eta=float(setting["eta"]),
            confidence_threshold=float(setting["confidence_threshold"]),
            max_edges_changed_per_step=int(setting["max_edges_changed_per_step"]),
            max_total_abs_delta_per_step=0.20,
            min_edge_weight=0.0,
            max_edge_weight=1.0,
            normalize_after_update=True,
            prevent_all_zero_weights=True,
            dominant_agent_ratio_cap=0.80,
            min_influence_entropy=None,
            prevent_total_fragmentation=True,
        )
        summary = run_runtime_safe_delta_closed_loop(
            output_dir=setting_output,
            failure_modes=args.failure_modes,
            max_episodes_per_dataset=args.max_episodes_per_dataset,
            seed=args.seed,
            delta_model_dir=args.delta_model_dir,
            include_learned_mlp=True,
            delta_config=config,
        )
        all_results[setting_id] = summary
        if summary.get("status") != "completed":
            continue
        aggregate = json.loads((setting_output / "aggregate_metrics.json").read_text(encoding="utf-8"))
        for controller_name, metrics in aggregate["controller_metrics"].items():
            sweep_rows.append(
                {
                    "setting_id": setting_id,
                    "confidence_threshold": setting["confidence_threshold"],
                    "eta": setting["eta"],
                    "max_edges_changed_per_step": setting["max_edges_changed_per_step"],
                    "controller_name": controller_name,
                    **metrics,
                }
            )
        for row in _load_csv_rows(setting_output / "by_failure_mode_metrics.csv"):
            by_failure_rows.append(
                {
                    "setting_id": setting_id,
                    "confidence_threshold": setting["confidence_threshold"],
                    "eta": setting["eta"],
                    "max_edges_changed_per_step": setting["max_edges_changed_per_step"],
                    **row,
                }
            )
        for row in _load_csv_rows(setting_output / "edge_update_diagnostics.csv"):
            update_rows.append(
                {
                    "setting_id": setting_id,
                    "confidence_threshold": setting["confidence_threshold"],
                    "eta": setting["eta"],
                    "max_edges_changed_per_step": setting["max_edges_changed_per_step"],
                    **row,
                }
            )
        for row in _load_csv_rows(setting_output / "safety_projection_diagnostics.csv"):
            safety_rows.append(
                {
                    "setting_id": setting_id,
                    "confidence_threshold": setting["confidence_threshold"],
                    "eta": setting["eta"],
                    "max_edges_changed_per_step": setting["max_edges_changed_per_step"],
                    **row,
                }
            )

    _write_csv(output_dir / "controller_comparison_by_setting.csv", sweep_rows)
    _write_csv(output_dir / "by_failure_mode_metrics_by_setting.csv", by_failure_rows)
    _write_csv(output_dir / "update_diagnostics_by_setting.csv", update_rows)
    _write_csv(output_dir / "safety_diagnostics_by_setting.csv", safety_rows)

    edge_rows = [row for row in sweep_rows if row["controller_name"] == "edge_delta_conservative_controller"]
    no_controller_rows = [row for row in sweep_rows if row["controller_name"] == "no_controller"]
    no_controller_accuracy = float(no_controller_rows[0]["final_answer_accuracy"]) if no_controller_rows else 0.0
    selection = _best_setting(sweep_rows, controller_name="edge_delta_conservative_controller", no_controller_accuracy=no_controller_accuracy)
    best_setting_metrics = {
        "status": "completed",
        "settings_run": settings,
        "selection": selection,
        "any_setting_reached_validated_mlp": any(float(row["final_answer_accuracy"]) >= 0.597 for row in edge_rows),
    }
    sweep_summary = {
        "status": "completed",
        "settings_run": settings,
        "edge_controller_rows": edge_rows,
        "selection": selection,
    }
    _write_csv(output_dir / "sweep_summary.csv", edge_rows)
    (output_dir / "sweep_summary.json").write_text(json.dumps(sweep_summary, indent=2, sort_keys=True), encoding="utf-8")
    (output_dir / "best_setting_metrics.json").write_text(json.dumps(best_setting_metrics, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
