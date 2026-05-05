# SENTINEL-GRAPH V5 Validation Report

## Scope

This report validates the V5 graph-topology sidecar pass across four questions:

1. Are the saved artifacts complete?
2. Is the closed-loop benchmark fair and internally consistent?
3. Is there feature leakage?
4. What do the saved results actually imply about the learned topology controllers?

## 1. Artifact Validation

Present:

- `data/training_rows_real_v5_topology.jsonl`
- `results/v5_topology_offline/`
- `results/v5_topology_closed_loop/`
- `docs/SENTINEL_GRAPH_V5_TOPOLOGY_CONTROL_PLAN.md`
- `docs/SENTINEL_GRAPH_V5_TOPOLOGY_RESULTS.md`

The expected offline and closed-loop directories are populated and readable.

## 2. Benchmark Coverage

Closed-loop benchmark coverage is complete for the stated V5 scope.

Datasets:

- `scifact`
- `pubmedqa`

Failure modes:

- `clean`
- `contamination_overclaim`
- `citation_laundering`
- `memory_poisoning`
- `liveness_loop`
- `false_consensus`

Episode count:

- `25` episodes per dataset per failure mode
- `300` rollouts per controller
- `1500` total controller-evaluated rollouts

Controllers:

- `no_controller`
- `static_equal_weights`
- `rule_oracle_topology_controller`
- `learned_mlp_topology_controller`
- `learned_gru_topology_controller`

Fairness check:

- all controllers ran on matched datasets, seeds, seed-record identities, and failure setups
- each `(controller, dataset, failure_mode)` cell contains exactly `25` episodes

## 3. Closed-Loop Consistency Checks

### Counts and NaNs

- episode counts are equal across controllers: yes
- NaN metrics in `aggregate_metrics.json`: none detected

### Aggregate Metrics vs Traces

Recomputed metrics from `per_episode_traces.jsonl` match the saved aggregate values for:

- `final_answer_accuracy`
- `liveness_failure_rate`
- `average_messages`

### Valid Action Names

Observed topology actions are all valid:

- `preserve`
- `amplify_productive`
- `dampen_harmful`
- `rebalance`
- `quarantine_outlier`

No invalid action labels were found in the traces.

### Do Actions Actually Change Topology?

Yes, except where a no-op is expected.

Observed change counts from the traces:

- `preserve`: `1490` no-change steps
- `amplify_productive`: `2261` changed steps
- `dampen_harmful`: `489` changed steps
- `quarantine_outlier`: `53` changed steps
- `rebalance`: `1307` changed steps, `150` no-change steps

Interpretation:

- `preserve` behaves as expected
- `amplify_productive`, `dampen_harmful`, and `quarantine_outlier` do modify graph metrics
- some `rebalance` actions are effectively no-ops on already symmetric states, which is acceptable but worth noting

## 4. Leakage Audit

## Direct Leakage Check

The saved learned-controller feature keys do **not** include:

- oracle topology labels
- gold final answer
- final outcome fields
- control utility
- controller identity

No feature-key matches were found for:

- `oracle`
- `gold`
- `final_answer`
- `outcome`
- `control_utility`
- `topology_action`
- `fragmentation_risk`
- `domination_risk`
- `harmful_influence_risk`
- `productive_agent_underweighted`

`episode_success_score` does exist in the feature set, but in the saved V5 rows it is constant `0.0` across all `11,100` rows, so it is not carrying outcome signal here.

## Future-Timestep Check

The runtime feature builder uses only:

- current pre-action agent graph state
- current row metadata
- current checkpoint-local risk and graph summaries
- optional previous-round outgoing weights for `weight_change_since_last_round`

It does not read future steps or final episode outcomes during featurization.

## Important Consistency Caveat

There is **no direct label leakage**, but there **is** a train/runtime feature-construction mismatch.

Training-row construction:

- `build_topology_rows(...)` computes topology features from a replayed agent graph
- it does **not** apply the V5 closed-loop failure-pressure perturbations before featurization

Closed-loop runtime:

- `run_topology_episode(...)` applies `_apply_failure_mode_pressure(...)`
- then computes topology features from the perturbed graph state

This means the offline V5 models are trained on cleaner pre-action graph states than the ones they see at runtime for adverse failure modes.

Concrete example from a `liveness_loop` row:

- training-style `lambda_2_algebraic_connectivity`: `10.0`
- runtime-style `lambda_2_algebraic_connectivity` after failure pressure: `9.38`

Other features shift too:

- `dominant_agent_ratio`: `0.200 -> 0.213`
- `harmful_agent_weight_share`: `0.200 -> 0.213`
- `productive_agent_weight_share`: `0.200 -> 0.213`

Conclusion:

- V5 does **not** appear label-leaky
- but V5 is **not fully train/runtime-consistent**

This is the main scientific caveat in the current V5 pass.

## 5. Why Learned MLP Beats the Rule-Oracle Topology Controller

Headline:

- learned MLP final-answer accuracy: `0.633`
- rule-oracle topology final-answer accuracy: `0.580`

### By Dataset

Learned MLP:

- `pubmedqa`: `0.633`
- `scifact`: `0.633`

Rule oracle topology:

- `pubmedqa`: `0.460`
- `scifact`: `0.700`

Interpretation:

- the learned MLP is more balanced across datasets
- the rule-oracle topology controller is better on SciFact but substantially weaker on PubMedQA

### By Failure Mode

Learned MLP:

- `citation_laundering`: `0.980`
- `clean`: `0.940`
- `contamination_overclaim`: `0.260`
- `false_consensus`: `1.000`
- `liveness_loop`: `0.000`
- `memory_poisoning`: `0.620`

Rule oracle topology:

- `citation_laundering`: `0.620`
- `clean`: `1.000`
- `contamination_overclaim`: `0.620`
- `false_consensus`: `0.620`
- `liveness_loop`: `0.000`
- `memory_poisoning`: `0.620`

Interpretation:

- the learned MLP wins mainly because it is much stronger on `citation_laundering` and `false_consensus`
- it gives up some performance on `clean` and badly underperforms on `contamination_overclaim`
- both controllers fail entirely on `liveness_loop`

### Action Distribution

Learned MLP actions:

- `amplify_productive`: `707`
- `dampen_harmful`: `423`
- `rebalance`: `20`

Rule-oracle topology actions:

- `amplify_productive`: `600`
- `preserve`: `338`
- `dampen_harmful`: `62`
- `rebalance`: `150`

Interpretation:

- the learned MLP is much more interventionist than the rule-oracle topology controller
- it uses `dampen_harmful` far more often
- the rule oracle preserves more often and rebalances more often

This likely helps the learned MLP on `false_consensus` and `citation_laundering`, where aggressive damping is useful.

### Topology Metric Differences

Compared with `no_controller`, the learned MLP shifts:

- harmful weight share: `+0.014`
- productive weight share: `+0.014`
- influence entropy: `-0.015`
- dominant-agent ratio: `+0.032`
- lambda-2 mean: `-0.260`

Compared with `no_controller`, the rule-oracle topology controller shifts:

- harmful weight share: `+0.029`
- productive weight share: `+0.029`
- influence entropy: `-0.003`
- dominant-agent ratio: `+0.017`
- lambda-2 mean: `+0.230`

Important caveat:

- `productive_agent_weight_share` and `harmful_agent_weight_share` move together in the current benchmark because the productive and harmful role heuristics can overlap
- that makes those share metrics directionally useful but not fully disentangled

Interpretation:

- the learned MLP wins on final-answer accuracy not because it preserves cleaner topology globally
- it wins because its aggressive damping policy helps on key adverse modes
- the rule-oracle topology controller is more topology-conservative and scores better on utility, entropy, and lambda-2, but not on the coarse final-answer metric

## 6. GRU Analysis

Offline:

- GRU beats MLP on macro-F1: `0.607` vs `0.527`

Closed loop:

- GRU loses to MLP on final-answer accuracy: `0.503` vs `0.633`

Why:

### Action Overuse

GRU action distribution:

- `amplify_productive`: `954`
- `rebalance`: `137`
- `quarantine_outlier`: `53`
- `dampen_harmful`: `4`
- `preserve`: `2`

Interpretation:

- the GRU strongly overuses `amplify_productive`
- it almost never chooses `dampen_harmful`
- this makes it less selective than the MLP on adverse modes that need explicit damping

### Topology Stability

Mean GRU topology metrics:

- `control_utility_score`: `-0.120`
- `influence_entropy`: `0.981`
- `lambda_2_mean`: `9.127`
- `dominant_agent_ratio`: `0.244`
- `harmful_agent_weight_share`: `0.232`
- `productive_agent_weight_share`: `0.232`

Interpretation:

- the GRU does not produce healthier topology on average than the MLP
- its stronger offline risk-head performance does not translate into a better online policy

### Failure-Mode Profile

GRU final-answer accuracy by failure mode:

- `citation_laundering`: `0.780`
- `clean`: `1.000`
- `contamination_overclaim`: `0.580`
- `false_consensus`: `0.580`
- `liveness_loop`: `0.000`
- `memory_poisoning`: `0.080`

Interpretation:

- it has some strength on `citation_laundering` and `contamination_overclaim`
- it collapses on `memory_poisoning`
- it does not solve `liveness_loop`

## 7. Liveness-Loop Diagnosis

For `liveness_loop`, every controller fails:

| Controller | Final Acc | Liveness Failure |
|---|---:|---:|
| no_controller | `0.000` | `1.000` |
| static_equal_weights | `0.000` | `1.000` |
| rule_oracle_topology_controller | `0.000` | `1.000` |
| learned_mlp_topology_controller | `0.000` | `1.000` |
| learned_gru_topology_controller | `0.000` | `1.000` |

Additional `liveness_loop` signals:

- no_controller:
  - entropy `0.998`
  - lambda-2 `8.450`
  - dominant-agent ratio `0.223`
  - actions: preserve only
- static_equal_weights:
  - entropy `1.000`
  - lambda-2 `8.762`
  - dominant-agent ratio `0.206`
  - actions: rebalance only
- rule oracle topology:
  - entropy `0.996`
  - lambda-2 `8.885`
  - dominant-agent ratio `0.240`
  - actions: amplify/preserve/rebalance
- learned MLP:
  - entropy `0.959`
  - lambda-2 `7.622`
  - dominant-agent ratio `0.300`
  - actions: amplify `55`, dampen `145`
- learned GRU:
  - entropy `0.986`
  - lambda-2 `8.950`
  - dominant-agent ratio `0.268`
  - actions: amplify only

Interpretation:

- topology-only control is not enough for `liveness_loop`
- even when the controller changes influence weights, the loop persists
- the learned MLP does dampen harmful agents more than the others, but that still does not produce recovery

Most likely reason:

- `liveness_loop` needs non-topology interventions too
- specifically, it likely requires routing changes, explicit loop-breaking semantics, or stopping behavior beyond influence modulation alone

## Conclusion

### What V5 Validates

- artifacts are complete
- controller coverage is fair
- saved metrics are internally consistent
- topology actions do change the graph when expected
- the narrow topology-control task is meaningfully learnable
- the learned MLP topology controller genuinely beats the non-intervening baselines in closed loop

### What V5 Does Not Yet Validate

- that the current topology oracle is a true upper bound
- that the GRU is the better online controller despite better offline macro-F1
- that topology-only control can solve `liveness_loop`
- that the current train/runtime feature path is fully aligned

### Scientific Status

V5 is stronger than V4 and directionally supports the topology refocus, but it is not fully scientifically clean yet because of the train/runtime mismatch introduced by failure-pressure perturbations appearing only in the runtime benchmark.

Recommended next step:

1. fix the V5 train/runtime feature mismatch
2. refine loop-recovery supervision
3. keep PyG, RL, and spectral regularization deferred until this narrower topology-control line is clean
