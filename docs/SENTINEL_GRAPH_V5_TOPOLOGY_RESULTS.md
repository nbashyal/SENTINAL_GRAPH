# SENTINEL-GRAPH V5 Topology Control Results

This document is the active topology-control results summary for the refocused repository.

Broad V1-V4 experiment artifacts now live under [archive/](../archive/README.md). The current mainline interpretation should be read through the V5.1 alignment follow-up at the end of this document.

## Summary

V5 refocused the learned sidecar on a narrower problem: topology control only.

That refocus helped.

Offline, the topology task is much more learnable than the broad V4 structured controller task. Closed loop, the learned MLP topology controller is now the best controller by final-answer accuracy, clearly beating both `no_controller` and `static_equal_weights`.

The result is promising but not complete. V5 improves the signal, but `liveness_loop` remains unsolved and the oracle-derived topology labels are still not a true upper bound.

## Active V5.1 Headline

The active validated result for the refocused repository is the **V5.1 aligned topology benchmark**, not the original V5 number.

Current closed-loop headline:

- `v5_1_learned_mlp_topology_controller = 0.597`
- `rule_oracle_topology_controller = 0.580`
- `no_controller = 0.333`
- `static_equal_weights = 0.333`

Interpretation:

- the aligned learned MLP still beats the non-intervening baselines
- it still slightly beats the current conservative topology oracle
- `dampen_harmful` remains the key helpful learned behavior
- `liveness_loop` remains unresolved for topology-only control

## Artifacts

Dataset:

- `data/training_rows_real_v5_topology.jsonl`

Offline:

- [results/v5_topology_offline/offline_comparison.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_topology_offline/offline_comparison.csv)

Closed loop:

- [results/v5_topology_closed_loop/aggregate_metrics.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_topology_closed_loop/aggregate_metrics.json)
- [results/v5_topology_closed_loop/controller_comparison.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_topology_closed_loop/controller_comparison.csv)
- [results/v5_topology_closed_loop/by_failure_mode_metrics.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_topology_closed_loop/by_failure_mode_metrics.csv)
- [results/v5_topology_closed_loop/spectral_diagnostics.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_topology_closed_loop/spectral_diagnostics.csv)

## Offline Results

| Model | Mean Accuracy | Mean Macro-F1 | Mean Weighted-F1 | Topology-Action Macro-F1 | Fragmentation-Risk Macro-F1 | Domination-Risk Macro-F1 | Harmful-Influence-Risk Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| weighted MLP topology controller | 0.634 | 0.527 | 0.608 | 0.241 | 0.600 | 0.693 | 0.489 |
| sequence-GRU topology controller | 0.645 | 0.607 | 0.663 | 0.256 | 0.675 | 0.665 | 0.763 |

Interpretation:

- The topology-only task is learnable.
- The sequence GRU is slightly stronger offline than the MLP, especially on the risk heads.
- Topology action prediction is still the hardest head, but the risk diagnostics are much more stable than the broad V4 structured package heads were.

## Closed-Loop Results

| Controller | Final Accuracy | Macro-F1 | Weighted-F1 | Liveness Failure | Avg Messages | Control Utility | Influence Entropy | Lambda-2 Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no_controller | 0.333 | 0.333 | 0.500 | 0.167 | 0.000 | 0.172 | 0.998 | 9.697 |
| static_equal_weights | 0.333 | 0.333 | 0.500 | 0.167 | 7.667 | -0.124 | 1.000 | 9.911 |
| rule_oracle_topology_controller | 0.580 | 0.398 | 0.672 | 0.167 | 3.207 | 0.362 | 0.995 | 9.927 |
| learned_mlp_topology_controller | 0.633 | 0.499 | 0.770 | 0.167 | 3.900 | 0.143 | 0.983 | 9.437 |
| learned_gru_topology_controller | 0.503 | 0.439 | 0.668 | 0.167 | 4.637 | -0.120 | 0.981 | 9.127 |

Main takeaways:

1. The learned MLP topology controller is the best controller by final-answer accuracy.
   - `0.633` versus `0.333` for `no_controller`
   - `0.633` versus `0.333` for `static_equal_weights`
   - `0.633` versus `0.580` for the current rule-oracle topology controller

2. The current rule-oracle topology controller is still the best by control utility score.
   - `0.362` versus `0.143` for learned MLP

3. The learned GRU is not the best closed-loop controller despite stronger offline macro-F1.
   - It tends to overuse `amplify_productive`, which reduces closed-loop balance.

4. Uniform rebalancing is not enough.
   - `static_equal_weights` matches `no_controller` on final accuracy and is much more expensive.

## Failure-Mode Findings

The failure-mode table is mixed rather than uniformly positive.

Best signs:

- The learned MLP is strong on `citation_laundering` and `false_consensus`.
- The learned MLP also improves `memory_poisoning` substantially relative to the non-intervening baselines.

Weak signs:

- `liveness_loop` remains at `0.000` final-answer accuracy for the learned MLP, learned GRU, and the current rule-oracle topology controller.
- The learned GRU struggles especially on `memory_poisoning` and `liveness_loop`.
- The current rule-oracle topology mapping is not a true upper bound for this narrower task.

So V5 improves the research direction, but it does not solve loop recovery yet.

## Why V5 Looks Better Than V4

V4 asked the controller to predict broad intervention semantics across diagnosis, memory, stop policy, and outcomes. That was too much for the first structured pass.

V5 instead asks a smaller question:

How should the sidecar shift agent influence and graph topology right now?

That narrower question is closer to the graph-control thesis of SENTINEL-GRAPH, and the results reflect that:

- offline learning is cleaner
- closed-loop learned control now beats the non-intervening baselines
- the controller behavior is easier to interpret

## Spectral Diagnostics

V5 includes spectral diagnostics only for analysis:

- `lambda_2` before action
- `lambda_2` after action
- `delta_lambda_2`
- component counts before and after
- graph density before and after

These diagnostics were added to understand topology health, not as a training objective. Spectral regularization is still deferred.

## Limitations

1. Final-answer accuracy is still a synthetic downstream metric.
   - It is more informative than in early V3 smoke testing, but it is still not a full scientific-answer evaluation.

2. The current oracle topology labels are heuristic.
   - They are derived from the existing rule system and graph pressures, not from a separately validated topology oracle.

3. `liveness_loop` remains unresolved.
   - This is now the clearest remaining failure mode for the topology-only controller line.

4. Cost comparisons are limited.
   - `cost_saved_vs_no_controller` is `0.0` because the topology-only baseline takes no intervention messages at all.

## Conclusion

V5 is the first pass after V3/V4 that clearly supports the narrower refocus.

What the numbers support:

- the topology-only problem is substantially better aligned than the V4 broad structured-control problem
- learned topology control can beat non-intervening baselines in closed loop
- the MLP is currently the best learned topology controller

What the numbers do not support yet:

- that topology control alone solves `liveness_loop`
- that the sequence model is automatically better online
- that PyG or RL should be the immediate next step

## Recommended Next Step

Stay on the V5 line before moving to PyG.

Most likely next work:

1. refine the topology oracle and action semantics for loop recovery
2. strengthen `liveness_loop` topology pressures and targets
3. add richer productive-versus-harmful role labeling
4. only then consider V5.1 or V3.1-style graph-native feasibility work

PyG, RL, and spectral regularization are still intentionally deferred.

## V5.1 Alignment Follow-Up

V5.1 is the train/runtime consistency pass on top of V5.

It does not change the topology-control thesis. It fixes one important caveat from V5:

- offline V5 rows were built from replayed graphs without the runtime failure-pressure perturbations
- closed-loop V5 features were computed after those perturbations

V5.1 resolves that mismatch by using one shared topology step-preparation path for:

- offline aligned row generation
- runtime feature extraction

The aligned dataset is:

- [data/training_rows_real_v5_1_topology_aligned.jsonl](/Users/nirmalbashyal/SENTINEL-GRAPH/data/training_rows_real_v5_1_topology_aligned.jsonl)

And the aligned results are:

- [results/v5_1_topology_offline/offline_comparison.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_1_topology_offline/offline_comparison.csv)
- [results/v5_1_topology_closed_loop/controller_comparison.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_1_topology_closed_loop/controller_comparison.csv)
- [docs/SENTINEL_GRAPH_V5_1_VALIDATION_REPORT.md](/Users/nirmalbashyal/SENTINEL-GRAPH/docs/SENTINEL_GRAPH_V5_1_VALIDATION_REPORT.md)

### V5 vs V5.1 Offline

| Model | Mean Accuracy | Mean Macro-F1 | Mean Weighted-F1 | Topology-Action Macro-F1 |
|---|---:|---:|---:|---:|
| V5 MLP | 0.634 | 0.527 | 0.608 | 0.241 |
| V5.1 MLP | 0.636 | 0.533 | 0.606 | 0.241 |
| V5 GRU | 0.645 | 0.607 | 0.663 | 0.256 |
| V5.1 GRU | 0.613 | 0.568 | 0.629 | 0.233 |

Interpretation:

- the aligned MLP is offline-stable relative to V5
- the aligned GRU loses some of its earlier offline advantage

### V5 vs V5.1 Closed Loop

| Controller | Final Accuracy | Macro-F1 | Weighted-F1 | Liveness Failure | Avg Messages | Control Utility |
|---|---:|---:|---:|---:|---:|---:|
| V5 learned MLP topology controller | 0.633 | 0.499 | 0.770 | 0.167 | 3.900 | 0.143 |
| V5.1 learned MLP topology controller | 0.597 | 0.476 | 0.740 | 0.167 | 3.913 | 0.249 |
| rule oracle topology controller | 0.580 | 0.398 | 0.672 | 0.167 | 3.207 | 0.362 |
| V5.1 learned GRU topology controller | 0.477 | 0.427 | 0.645 | 0.167 | 4.703 | -0.306 |

Interpretation:

- V5.1 does not improve the V5 headline MLP score
- V5.1 still preserves the main result:
  - aligned learned MLP beats `no_controller`
  - aligned learned MLP beats `static_equal_weights`
  - aligned learned MLP still slightly beats the current conservative topology oracle
- the aligned result is more trustworthy, even though it is modestly weaker

### Why The Score Dropped Slightly

The main behavioral shift is in action mix.

Observed action counts:

- V5 learned MLP:
  - `amplify_productive`: `707`
  - `dampen_harmful`: `423`
  - `rebalance`: `20`
- V5.1 learned MLP:
  - `amplify_productive`: `857`
  - `dampen_harmful`: `269`
  - `rebalance`: `24`

So `dampen_harmful` remains the key beneficial behavior, but the aligned MLP uses it less aggressively. That likely explains the drop from `0.633` to `0.597`.

### What Did Not Change

Two important conclusions are unchanged:

1. no direct label leakage was found in V5 or V5.1
2. `liveness_loop` remains unresolved for every topology-only controller

So V5.1 makes the topology result cleaner and more defensible, but it does not remove the need for future loop-specific control semantics.

## Classical Topology Baseline

For paper-facing comparison, we also added a transparent deterministic
`classical_topology_controller` that uses threshold rules over runtime-available
topology features:

- damp harmful branches when harmful influence risk is high
- amplify productive branches when they appear underweighted
- rebalance under concentration or fragmentation pressure
- preserve otherwise

Artifacts:

- [results/v5_classical_topology_baseline/controller_comparison.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_classical_topology_baseline/controller_comparison.csv)
- [results/v5_classical_topology_baseline/by_failure_mode_metrics.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_classical_topology_baseline/by_failure_mode_metrics.csv)
- [docs/SENTINEL_GRAPH_CLASSICAL_TOPOLOGY_BASELINE.md](/Users/nirmalbashyal/SENTINEL-GRAPH/docs/SENTINEL_GRAPH_CLASSICAL_TOPOLOGY_BASELINE.md)

Closed-loop comparison:

| Controller | Final Accuracy | Macro-F1 | Weighted-F1 | Liveness Failure | Avg Messages | Control Utility |
|---|---:|---:|---:|---:|---:|---:|
| classical_topology_controller | 0.333 | 0.333 | 0.500 | 0.167 | 2.167 | -0.017 |
| v5_1_learned_mlp_topology_controller | 0.597 | 0.476 | 0.740 | 0.167 | 3.913 | 0.249 |
| rule_oracle_topology_controller | 0.580 | 0.398 | 0.672 | 0.167 | 3.207 | 0.362 |

Interpretation:

- the classical baseline is worthwhile as a transparent graph-control reference
- it does not beat `no_controller` or `static_equal_weights` on final-answer
  accuracy
- it does not challenge the learned MLP result
- it helps mainly on `clean` and `memory_poisoning`
- it remains brittle on `citation_laundering`, `contamination_overclaim`,
  `false_consensus`, and `liveness_loop`

Behaviorally, the classical controller ends up using a narrow action palette:

- `amplify_productive`: `300`
- `dampen_harmful`: `350`
- `preserve`: `500`

It did not meaningfully use richer topology correction in this benchmark, and
that simplicity likely explains why it underperforms the learned MLP.

## V5.3 Group-Regularized MLP Follow-Up

V5.3 is a small refinement pass on top of the aligned V5.1 MLP.

It tests two ideas suggested by V5.2:

1. prune noisy global topology groups using an ablation-informed feature subset
2. regularize the full model with feature-group dropout

Artifacts:

- [results/v5_3_group_regularized_mlp/offline/offline_summary.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_3_group_regularized_mlp/offline/offline_summary.csv)
- [results/v5_3_group_regularized_mlp/closed_loop/controller_comparison.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_3_group_regularized_mlp/closed_loop/controller_comparison.csv)
- [docs/SENTINEL_GRAPH_V5_3_GROUP_REGULARIZED_MLP.md](/Users/nirmalbashyal/SENTINEL-GRAPH/docs/SENTINEL_GRAPH_V5_3_GROUP_REGULARIZED_MLP.md)

Offline comparison:

| Variant | Mean Accuracy | Mean Macro-F1 | Mean Weighted-F1 | Topology-Action Macro-F1 |
|---|---:|---:|---:|---:|
| V5.1 aligned MLP | 0.636 | 0.533 | 0.606 | 0.241 |
| V5.3 ablation-informed MLP | 0.674 | 0.593 | 0.682 | 0.324 |
| V5.3 group-dropout MLP | 0.618 | 0.489 | 0.575 | 0.237 |

Closed-loop comparison:

| Controller | Final Accuracy | Macro-F1 | Weighted-F1 | Liveness Failure | Avg Messages | Control Utility |
|---|---:|---:|---:|---:|---:|---:|
| `v5_1_learned_mlp_topology_controller` | 0.597 | 0.476 | 0.740 | 0.167 | 3.913 | 0.249 |
| `v5_3_ablation_informed_mlp` | 0.487 | 0.346 | 0.595 | 0.167 | 2.437 | 0.263 |
| `v5_3_group_dropout_mlp` | 0.557 | 0.472 | 0.715 | 0.167 | 3.837 | 0.177 |

Interpretation:

- the ablation-informed subset looks better offline but worse online
- the group-dropout model is more stable than the ablation-informed variant,
  but still does not beat V5.1
- so V5.3 does **not** replace V5.1 as the paper headline model

Behaviorally:

- the ablation-informed model overuses `preserve` and `rebalance`
- that likely sacrifices the stronger `dampen_harmful` behavior that made V5.1
  work well on `citation_laundering` and `false_consensus`
- the group-dropout model keeps a closer action mix to V5.1, but still loses
  some downstream accuracy

Failure-mode note:

- V5.3 ablation-informed improves `contamination_overclaim` relative to V5.1
- but it gives back too much performance on `citation_laundering` and
  `false_consensus`
- `liveness_loop` remains unresolved for every V5.3 variant
