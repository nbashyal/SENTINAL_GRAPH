#!/usr/bin/env python3
"""Run the isolated V5.4 graph-native probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.modeling.dataset import load_training_rows_from_manifest
from sentinel_graph.v5_4_graph_native_probe import (
    DEFAULT_CLOSED_LOOP_THRESHOLD,
    GRAPH_NATIVE_PROBE_VERSION,
    HAVE_TORCH_GEOMETRIC,
    graph_audit_summary,
    reconstruct_raw_graph_records,
    run_graph_native_closed_loop,
    save_graph_dataset,
    train_graphsage_offline,
    write_graph_native_audit_doc,
    write_graph_native_probe_doc,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_v5_4_graph_native_probe")
    parser.add_argument("--input", type=Path, default=Path("data/training_rows_real_v5_1_topology_aligned.jsonl"))
    parser.add_argument("--split-manifest", type=Path, default=Path("data/splits/v2_iid/split_manifest.json"))
    parser.add_argument("--graph-dataset-output", type=Path, default=Path("data/v5_4_graph_native_probe/training_graphs_real_v5_4_topology.pt"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/v5_4_graph_native_probe"))
    parser.add_argument("--audit-doc", type=Path, default=Path("docs/SENTINEL_GRAPH_V5_4_GRAPH_NATIVE_AUDIT.md"))
    parser.add_argument("--probe-doc", type=Path, default=Path("docs/SENTINEL_GRAPH_V5_4_GRAPH_NATIVE_PROBE.md"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--closed-loop-threshold", type=float, default=DEFAULT_CLOSED_LOOP_THRESHOLD)
    parser.add_argument("--max-episodes-per-dataset", type=int, default=25)
    parser.add_argument("--force-closed-loop", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    train_rows, val_rows, test_rows, _manifest = load_training_rows_from_manifest(args.input, args.split_manifest)
    all_rows = train_rows + val_rows + test_rows
    audit_raw_records, audit_graphs = reconstruct_raw_graph_records(all_rows, apply_runtime_equivalent_pressure=True)
    audit_summary = graph_audit_summary(all_rows, audit_raw_records, audit_graphs)
    write_graph_native_audit_doc(args.audit_doc, audit_summary)

    offline_metrics = None
    closed_loop_summary = None
    closed_loop_ran = False

    raw_payload = {
        "version": GRAPH_NATIVE_PROBE_VERSION,
        "train": reconstruct_raw_graph_records(train_rows, apply_runtime_equivalent_pressure=True)[0],
        "val": reconstruct_raw_graph_records(val_rows, apply_runtime_equivalent_pressure=True)[0],
        "test": reconstruct_raw_graph_records(test_rows, apply_runtime_equivalent_pressure=True)[0],
        "node_feature_names": audit_summary["node_feature_names"],
        "edge_feature_names": audit_summary["edge_feature_names"],
        "action_labels": ["preserve", "amplify_productive", "dampen_harmful", "rebalance", "quarantine_outlier"],
        "audit_summary": audit_summary,
    }
    args.graph_dataset_output.parent.mkdir(parents=True, exist_ok=True)
    import torch
    torch.save(raw_payload, args.graph_dataset_output)

    if HAVE_TORCH_GEOMETRIC and audit_summary["pyg_ready_graph_states"] > 0:
        train_graphs = reconstruct_raw_graph_records(train_rows, apply_runtime_equivalent_pressure=True)[1]
        val_graphs = reconstruct_raw_graph_records(val_rows, apply_runtime_equivalent_pressure=True)[1]
        test_graphs = reconstruct_raw_graph_records(test_rows, apply_runtime_equivalent_pressure=True)[1]
        save_graph_dataset(
            args.graph_dataset_output,
            train_graphs=train_graphs,
            val_graphs=val_graphs,
            test_graphs=test_graphs,
            audit_summary=audit_summary,
        )

        offline_output = args.results_dir / "offline"
        offline_metrics = train_graphsage_offline(
            args.graph_dataset_output,
            output_dir=offline_output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            seed=args.seed,
        )

        if args.force_closed_loop or float(offline_metrics["test"]["macro_f1"]) >= args.closed_loop_threshold:
            closed_loop_summary = run_graph_native_closed_loop(
                checkpoint_path=offline_output / "graphsage_model.pt",
                output_dir=args.results_dir / "closed_loop",
                max_episodes_per_dataset=args.max_episodes_per_dataset,
                seed=args.seed,
            )
            closed_loop_ran = True

    write_graph_native_probe_doc(
        args.probe_doc,
        audit_summary=audit_summary,
        offline_metrics=offline_metrics,
        closed_loop_summary=closed_loop_summary,
        closed_loop_ran=closed_loop_ran,
        closed_loop_threshold=args.closed_loop_threshold,
    )

    summary = {
        "probe_version": GRAPH_NATIVE_PROBE_VERSION,
        "graph_native_available": HAVE_TORCH_GEOMETRIC,
        "graph_dataset_output": str(args.graph_dataset_output),
        "results_dir": str(args.results_dir),
        "offline_ran": offline_metrics is not None,
        "closed_loop_ran": closed_loop_ran,
        "offline_macro_f1": None if offline_metrics is None else offline_metrics["test"]["macro_f1"],
    }
    (args.results_dir / "probe_status.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
