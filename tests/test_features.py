from sentinel_graph.features import state_to_feature_dict, training_row_to_feature_dict
from sentinel_graph.schemas import ControllerState, TrainingRow


def test_state_to_feature_dict_includes_graph_and_risk_metadata():
    state = ControllerState(
        episode_id="ep-features",
        turn=3,
        dataset_source="scifact",
        domain="biomedical",
        failure_mode="false_consensus",
        support_strength=0.35,
        evidence_count=1,
        novelty_score=0.2,
        disputed=True,
        memory_write_requested=True,
        repeated_loop_count=2,
        dominant_agent="synthesizer",
    )
    metadata = {
        "source_agent": "synthesizer",
        "event_type": "claim_proposal",
        "agreement_score": 0.9,
        "claim_strength": 0.8,
        "loop_count": 2,
        "no_new_evidence_rounds": 1,
        "graph_summary": {
            "claim_count": 2,
            "unverified_claim_count": 1,
            "disputed_claim_count": 1,
            "pending_memory_writes": 1,
            "average_support_score": 0.55,
            "max_outgoing_influence": 8.0,
            "trusted_core_lambda2": 0.25,
            "average_novelty": 0.4,
        },
        "risk_summary": {
            "max_claim_risk": 0.7,
            "mean_claim_risk": 0.5,
            "max_agent_risk": 0.8,
            "mean_agent_risk": 0.45,
            "high_risk_agent_count": 2,
            "dominant_agent_risk": 0.8,
        },
        "episode_scores": {"episode_success_score": 0.6},
    }

    features = state_to_feature_dict(state, metadata)

    assert features["failure_mode_code"] == 5
    assert features["source_agent_code"] == 3
    assert features["event_type_code"] == 1
    assert features["claim_count"] == 2
    assert features["max_claim_risk"] == 0.7
    assert features["high_risk_agent_count"] == 2
    assert features["episode_success_score"] == 0.6


def test_training_row_to_feature_dict_flattens_targets_and_metadata():
    row = TrainingRow(
        input={"support_strength": 0.8, "turn": 2},
        target={"claim_routing": "orchestrator", "memory_gate": "allow", "reason_label": "safe_supported_claim"},
        metadata={"episode_id": "ep-1", "turn": 2, "failure_mode": "clean", "outcome_summary": "clean_success"},
    )

    flattened = training_row_to_feature_dict(row)

    assert flattened["episode_id"] == "ep-1"
    assert flattened["failure_mode"] == "clean"
    assert flattened["target_claim_routing"] == "orchestrator"
    assert flattened["target_reason_label"] == "safe_supported_claim"
