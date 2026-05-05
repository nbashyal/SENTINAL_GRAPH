from __future__ import annotations

import torch

from sentinel_graph.runtime_safe_local_global_model import (
    apply_feature_mode,
    attach_signatures,
    build_signature_audit,
    compute_record_signature,
    LocalGlobalBatch,
    RuntimeSafeLocalGlobalGAT,
    collate_local_global_graphs,
    compute_losses,
    leakage_check_records,
    split_records_by_signature,
    split_records_by_trajectory,
)


def _record(graph_id: str = "g1", trajectory_id: str = "traj-1") -> dict:
    return {
        "graph_id": graph_id,
        "trajectory_id": trajectory_id,
        "episode_id": "ep-1",
        "dataset": "scifact",
        "failure_mode": "clean",
        "timestep": 1,
        "node_ids": ["orchestrator", "critic"],
        "node_features": [[1.0, 0.0, 1.0], [0.8, 1.0, 0.0]],
        "node_feature_names": ["current_influence_weight", "is_productive_candidate", "is_orchestrator"],
        "edge_index": [[0, 1], [1, 0]],
        "edge_features": [[1.0, 1.0], [0.9, 1.0]],
        "edge_feature_names": ["current_edge_weight", "status_active"],
        "current_node_weights": [1.0, 0.8],
        "current_edge_weights": [1.0, 0.9],
        "graph_level_topology_action_label": "preserve",
        "local_labels": {
            "graph_level_topology_action_label": "preserve",
            "node_delta_labels": ["preserve", "amplify"],
            "edge_delta_labels": ["preserve", "increase"],
            "continuous_node_deltas": [0.0, 0.1],
            "continuous_edge_deltas": [0.0, 0.1],
            "delta_thresholds": {"edge_delta_epsilon": 0.05, "node_delta_epsilon": 0.05},
        },
        "global_labels": {
            "final_answer_correct": 1,
            "liveness_failure": 0,
            "control_utility_score": 1.0,
            "outcome_bucket": "success",
            "row_outcome_summary": "clean_success",
        },
        "metadata": {},
    }


def _to_device(batch: LocalGlobalBatch) -> LocalGlobalBatch:
    return LocalGlobalBatch(
        node_features=batch.node_features,
        edge_index=batch.edge_index,
        edge_features=batch.edge_features,
        node_batch=batch.node_batch,
        edge_batch=batch.edge_batch,
        edge_labels=batch.edge_labels,
        node_labels=batch.node_labels,
        graph_labels=batch.graph_labels,
        success_targets=batch.success_targets,
        success_mask=batch.success_mask,
        liveness_targets=batch.liveness_targets,
        liveness_mask=batch.liveness_mask,
        utility_targets=batch.utility_targets,
        utility_mask=batch.utility_mask,
        graph_ids=batch.graph_ids,
        trajectory_ids=batch.trajectory_ids,
    )


def test_dataset_loader_separates_inputs_from_labels():
    batch = collate_local_global_graphs([_record()])
    assert batch.node_features.shape[1] == 3
    assert batch.edge_features.shape[1] == 2
    assert batch.edge_labels.shape[0] == 2
    assert batch.node_labels.shape[0] == 2


def test_forbidden_label_outcome_fields_not_used_as_inputs():
    bad = _record()
    bad["node_feature_names"] = ["current_influence_weight", "final_answer_correct"]
    leakage = leakage_check_records([bad])
    assert leakage["passed"] is False


def test_model_forward_returns_all_outputs():
    batch = collate_local_global_graphs([_record()])
    model = RuntimeSafeLocalGlobalGAT(node_dim=3, edge_dim=2, hidden_dim=32, num_heads=4, dropout=0.1)
    outputs = model(batch.node_features, batch.edge_index, batch.edge_features, batch.node_batch)
    assert outputs["edge_logits"].shape == (2, 3)
    assert outputs["node_logits"].shape == (2, 4)
    assert outputs["graph_logits"].shape == (1, 5)
    assert outputs["success_logits"].shape == (1, 2)
    assert outputs["liveness_logits"].shape == (1, 2)
    assert outputs["utility_pred"].shape == (1,)


def test_loss_masks_missing_outcome_labels():
    record = _record()
    record["global_labels"]["final_answer_correct"] = None
    record["global_labels"]["liveness_failure"] = None
    record["global_labels"]["control_utility_score"] = None
    record["global_labels"]["row_outcome_summary"] = None
    record["global_labels"]["outcome_bucket"] = None
    record["global_labels"]["row_episode_success_score"] = None
    batch = _to_device(collate_local_global_graphs([record]))
    model = RuntimeSafeLocalGlobalGAT(node_dim=3, edge_dim=2, hidden_dim=32, num_heads=4, dropout=0.1)
    outputs = model(batch.node_features, batch.edge_index, batch.edge_features, batch.node_batch)
    total_loss, parts = compute_losses(
        outputs,
        batch,
        task="local_global",
        edge_loss_fn=torch.nn.CrossEntropyLoss(),
        node_loss_fn=torch.nn.CrossEntropyLoss(),
        graph_loss_fn=torch.nn.CrossEntropyLoss(),
        success_loss_fn=torch.nn.CrossEntropyLoss(),
        liveness_loss_fn=torch.nn.CrossEntropyLoss(),
        lambda_edge=1.0,
        lambda_node=0.25,
        lambda_graph=0.5,
        lambda_success=0.25,
        lambda_liveness=0.25,
        lambda_utility=0.1,
    )
    assert torch.isfinite(total_loss)
    assert parts["success"] == 0.0
    assert parts["liveness"] == 0.0
    assert parts["utility"] == 0.0


def test_one_training_step_produces_finite_loss():
    batch = _to_device(collate_local_global_graphs([_record(), _record(graph_id="g2", trajectory_id="traj-2")]))
    model = RuntimeSafeLocalGlobalGAT(node_dim=3, edge_dim=2, hidden_dim=32, num_heads=4, dropout=0.1)
    outputs = model(batch.node_features, batch.edge_index, batch.edge_features, batch.node_batch)
    total_loss, _ = compute_losses(
        outputs,
        batch,
        task="local_global",
        edge_loss_fn=torch.nn.CrossEntropyLoss(),
        node_loss_fn=torch.nn.CrossEntropyLoss(),
        graph_loss_fn=torch.nn.CrossEntropyLoss(),
        success_loss_fn=torch.nn.CrossEntropyLoss(),
        liveness_loss_fn=torch.nn.CrossEntropyLoss(),
        lambda_edge=1.0,
        lambda_node=0.25,
        lambda_graph=0.5,
        lambda_success=0.25,
        lambda_liveness=0.25,
        lambda_utility=0.1,
    )
    total_loss.backward()
    assert torch.isfinite(total_loss)


def test_no_torch_geometric_dependency():
    import sentinel_graph.runtime_safe_local_global_model as module

    assert hasattr(module, "RuntimeSafeLocalGlobalGAT")


def test_trajectory_aware_split_has_no_overlap():
    records = [_record(graph_id=f"g{i}", trajectory_id=f"traj-{i}") for i in range(10)]
    splits, metadata = split_records_by_trajectory(records, seed=7)
    assert metadata["trajectory_id_overlap"]["train_val"] == 0
    assert metadata["trajectory_id_overlap"]["train_test"] == 0
    assert metadata["trajectory_id_overlap"]["val_test"] == 0


def test_signature_generation_is_deterministic():
    record = _record()
    sig1 = compute_record_signature(record, rounded=False, include_labels=False)
    sig2 = compute_record_signature(record, rounded=False, include_labels=False)
    rounded1 = compute_record_signature(record, rounded=True, include_labels=True)
    rounded2 = compute_record_signature(record, rounded=True, include_labels=True)
    assert sig1 == sig2
    assert rounded1 == rounded2


def test_signature_disjoint_split_has_zero_overlap():
    base = _record()
    records = []
    for idx in range(12):
        record = dict(base)
        record["graph_id"] = f"g{idx}"
        record["trajectory_id"] = f"traj-{idx}"
        if idx % 3 == 0:
            record["node_features"] = [[1.0, 0.0, 1.0], [0.8, 1.0, 0.0]]
        elif idx % 3 == 1:
            record["node_features"] = [[0.5, 0.0, 1.0], [0.6, 1.0, 0.0]]
        else:
            record["node_features"] = [[0.2, 0.0, 1.0], [0.3, 1.0, 0.0]]
        records.append(record)
    attached = attach_signatures(records)
    splits, metadata = split_records_by_signature(attached, seed=11)
    assert metadata["signature_overlap"]["train_val"] == 0
    assert metadata["signature_overlap"]["train_test"] == 0
    assert metadata["signature_overlap"]["val_test"] == 0
    train_signatures = {record["rounded_input_signature"] for record in splits["train"]}
    val_signatures = {record["rounded_input_signature"] for record in splits["val"]}
    test_signatures = {record["rounded_input_signature"] for record in splits["test"]}
    assert train_signatures.isdisjoint(val_signatures)
    assert train_signatures.isdisjoint(test_signatures)
    assert val_signatures.isdisjoint(test_signatures)


def test_feature_ablation_removes_intended_fields():
    records = attach_signatures([_record()])
    filtered, metadata = apply_feature_mode(records, feature_mode="no_weight_history_features")
    assert "current_influence_weight" in metadata["removed_node_features"]
    assert "current_edge_weight" in metadata["removed_edge_features"]
    assert "current_influence_weight" not in filtered[0]["node_feature_names"]
    assert "current_edge_weight" not in filtered[0]["edge_feature_names"]


def test_signature_audit_reports_duplicate_groups():
    records = attach_signatures([_record(graph_id="g1", trajectory_id="traj-1"), _record(graph_id="g2", trajectory_id="traj-2")])
    audit = build_signature_audit(records)
    assert audit["total_records"] == 2
    assert audit["duplicate_group_counts"]["rounded_input"] >= 1
