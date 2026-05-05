# SENTINEL-GRAPH V5.3 Group-Regularized Topology MLP

V5.3 is a small paper-oriented refinement pass on top of the validated V5.1
aligned topology controller.

It does **not** change the core thesis. It tests whether ablation-informed
feature selection or group-aware regularization can improve the topology MLP
without adding PyG, RL, or spectral regularization.

## Setup

Data:

- [data/training_rows_real_v5_1_topology_aligned.jsonl](/Users/nirmalbashyal/SENTINEL-GRAPH/data/training_rows_real_v5_1_topology_aligned.jsonl)

Offline outputs:

- [results/v5_3_group_regularized_mlp/offline/offline_summary.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_3_group_regularized_mlp/offline/offline_summary.csv)

Closed-loop outputs:

- [results/v5_3_group_regularized_mlp/closed_loop/controller_comparison.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_3_group_regularized_mlp/closed_loop/controller_comparison.csv)
- [results/v5_3_group_regularized_mlp/closed_loop/by_failure_mode_metrics.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_3_group_regularized_mlp/closed_loop/by_failure_mode_metrics.csv)
- [results/v5_3_group_regularized_mlp/closed_loop/action_distribution.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_3_group_regularized_mlp/closed_loop/action_distribution.csv)

Variants:

1. `v5_1_learned_mlp_topology_controller`
   - validated aligned baseline
2. `v5_3_ablation_informed_mlp`
   - keeps `edge_relation_features`
   - keeps `failure_pressure_or_risk_features`
   - keeps `non_graph_baseline_features`
   - excludes `graph_connectivity_features`
   - excludes `influence_weight_features`
3. `v5_3_group_dropout_mlp`
   - uses full aligned features
   - applies feature-group dropout during training

## Offline Results

| Variant | Feature Mask | Mean Accuracy | Mean Macro-F1 | Mean Weighted-F1 | Topology-Action Macro-F1 |
|---|---|---:|---:|---:|---:|
| V5.1 aligned MLP | `full_v5_1_features` | 0.636 | 0.533 | 0.606 | 0.241 |
| V5.3 ablation-informed MLP | `ablation_informed` | 0.674 | 0.593 | 0.682 | 0.324 |
| V5.3 group-dropout MLP | `full_v5_1_features` + group dropout | 0.618 | 0.489 | 0.575 | 0.237 |

Interpretation:

- ablation-informed feature selection looks clearly better offline
- group dropout does not improve the offline topology-action head
- edge-relation plus pressure/risk features remain the strongest-looking subset

## Closed-Loop Results

| Controller | Final Accuracy | Macro-F1 | Weighted-F1 | Liveness Failure | Avg Messages | Control Utility |
|---|---:|---:|---:|---:|---:|---:|
| `v5_1_learned_mlp_topology_controller` | 0.597 | 0.476 | 0.740 | 0.167 | 3.913 | 0.249 |
| `v5_3_ablation_informed_mlp` | 0.487 | 0.346 | 0.595 | 0.167 | 2.437 | 0.263 |
| `v5_3_group_dropout_mlp` | 0.557 | 0.472 | 0.715 | 0.167 | 3.837 | 0.177 |
| `rule_oracle_topology_controller` | 0.580 | 0.398 | 0.672 | 0.167 | 3.207 | 0.362 |
| `no_controller` | 0.333 | 0.333 | 0.500 | 0.167 | 0.000 | 0.172 |
| `static_equal_weights` | 0.333 | 0.333 | 0.500 | 0.167 | 7.667 | -0.124 |

## Key Findings

### Does ablation-informed feature selection improve over V5.1?

No in closed loop.

- offline it improves strongly: `0.593` macro-F1 versus `0.533`
- closed loop it regresses badly: `0.487` versus `0.597`

The main behavioral problem is action mix:

- the ablation-informed model becomes much more conservative
- it uses far more `preserve` and `rebalance`
- it uses much less `dampen_harmful`

That appears to help control utility slightly, but it hurts the main downstream
answer metric.

### Does group dropout improve closed-loop robustness?

Not enough to replace V5.1.

- `v5_3_group_dropout_mlp = 0.557`
- `v5_1_learned_mlp_topology_controller = 0.597`

Group dropout is closer to the V5.1 baseline than the ablation-informed model,
but it still underperforms overall.

### Does regularization reduce overdependence on non-graph features?

Not decisively.

V5.3 suggests that simply removing noisy global groups is not enough. The
ablation-informed model likely discards some coarse but still operationally
useful influence cues. Group dropout regularization is safer, but in this first
pass it does not clearly improve generalization.

### Do edge-relation features remain important?

Yes.

V5.2 already showed that removing `edge_relation_features` hurts badly. V5.3
does not overturn that. The ablation-informed model keeps edge-relation
features, and its offline gains are consistent with those local relation signals
still carrying useful information.

### Does V5.3 improve `citation_laundering` or `false_consensus`?

No overall.

Compared with V5.1:

- `citation_laundering`
  - V5.1 MLP: `0.94`
  - V5.3 ablation-informed: `0.50`
  - V5.3 group-dropout: `0.62`
- `false_consensus`
  - V5.1 MLP: `0.94`
  - V5.3 ablation-informed: `0.52`
  - V5.3 group-dropout: `0.96`

The only clear local gain is that the ablation-informed model improves
`contamination_overclaim` from `0.14` to `0.46`, but it gives up too much on
the stronger V5.1 failure modes.

### Does `liveness_loop` remain unresolved?

Yes.

All V5.3 variants still score `0.000` on `liveness_loop` with
`liveness_failure_rate = 1.000` for that failure mode.

## Bottom Line

V5.3 is a useful refinement attempt, but it does **not** replace V5.1 as the
paper headline model.

What V5.3 supports:

- the V5.2 ablation story was real: local edge-relation signals matter
- naive pruning of noisy global groups can improve offline metrics
- online topology control still depends on preserving the right intervention mix,
  especially `dampen_harmful`

What V5.3 does not support:

- that the ablation-informed subset is the best online controller
- that group dropout alone is enough to beat the validated V5.1 MLP

So the honest paper conclusion remains:

- **V5.1 aligned learned MLP remains the strongest validated topology
  controller**
- V5.3 is an informative negative/partial result, not a replacement headline
