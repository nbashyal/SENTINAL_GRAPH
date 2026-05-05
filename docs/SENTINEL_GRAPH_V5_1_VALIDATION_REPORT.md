# SENTINEL-GRAPH V5.1 Validation Report

## Scope

V5.1 is a train/runtime consistency pass over the V5 topology controller line.

It does not add new controller families. It only:

- aligns offline row generation with the runtime topology feature path
- retrains the topology MLP and topology GRU on the aligned rows
- reruns the same closed-loop benchmark with matched coverage

## Train/Runtime Alignment Status

### Is the V5 mismatch fixed?

Yes.

V5.1 introduces a single shared step-preparation path in [sentinel_graph/v5_topology.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/v5_topology.py), centered on `prepare_topology_step(...)`.

Both:

- offline aligned row generation
- closed-loop runtime featurization

now call the same shared logic for:

- productive/harmful agent role inference
- failure-pressure perturbation
- topology feature extraction
- topology-label derivation
- runtime-alignment metadata stamping

The aligned dataset is:

- [data/training_rows_real_v5_1_topology_aligned.jsonl](/Users/nirmalbashyal/SENTINEL-GRAPH/data/training_rows_real_v5_1_topology_aligned.jsonl)

And its rows include:

- `perturbation_applied`
- `perturbation_type`
- `feature_schema_version`
- `topology_feature_source = runtime_aligned`

### Is direct leakage still absent?

Yes, based on the same audit criteria used for V5.

No direct feature dependence was found on:

- oracle topology labels
- gold final answers
- final outcomes
- control utility
- controller identity
- future timesteps

The V5 caveat about mismatch is what V5.1 addresses. It was not direct leakage, and V5.1 does not introduce any new direct leakage path.

## Offline Results

Comparison artifact:

- [results/v5_1_topology_offline/offline_comparison.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_1_topology_offline/offline_comparison.csv)

| Model | Mean Accuracy | Mean Macro-F1 | Mean Weighted-F1 | Topology-Action Macro-F1 |
|---|---:|---:|---:|---:|
| V5 MLP | 0.634 | 0.527 | 0.608 | 0.241 |
| V5 GRU | 0.645 | 0.607 | 0.663 | 0.256 |
| V5.1 MLP | 0.636 | 0.533 | 0.606 | 0.241 |
| V5.1 GRU | 0.613 | 0.568 | 0.629 | 0.233 |

Interpretation:

- V5.1 MLP is essentially stable offline relative to V5 MLP.
- V5.1 GRU regresses offline relative to V5 GRU.
- Alignment does not break the MLP, but it appears to reduce the GRU’s apparent offline advantage.

## Closed-Loop Results

Benchmark artifact:

- [results/v5_1_topology_closed_loop/controller_comparison.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_1_topology_closed_loop/controller_comparison.csv)

| Controller | Final Accuracy | Macro-F1 | Weighted-F1 | Liveness Failure | Avg Messages | Control Utility |
|---|---:|---:|---:|---:|---:|---:|
| no_controller | 0.333 | 0.333 | 0.500 | 0.167 | 0.000 | 0.172 |
| static_equal_weights | 0.333 | 0.333 | 0.500 | 0.167 | 7.667 | -0.124 |
| rule_oracle_topology_controller | 0.580 | 0.398 | 0.672 | 0.167 | 3.207 | 0.362 |
| V5 learned MLP topology controller | 0.633 | 0.499 | 0.770 | 0.167 | 3.900 | 0.143 |
| V5.1 learned MLP topology controller | 0.597 | 0.476 | 0.740 | 0.167 | 3.913 | 0.249 |
| V5.1 learned GRU topology controller | 0.477 | 0.427 | 0.645 | 0.167 | 4.703 | -0.306 |

## Key Validation Answers

### Does V5.1 reproduce or improve the V5 learned MLP result?

Partially reproduces, but does not improve.

- V5 learned MLP: `0.633`
- V5.1 learned MLP: `0.597`

So the aligned MLP regresses modestly, but remains strong.

### Does V5.1 learned MLP still beat `no_controller` and `static_equal_weights`?

Yes.

- V5.1 learned MLP: `0.597`
- `no_controller`: `0.333`
- `static_equal_weights`: `0.333`

### Does V5.1 learned MLP still beat or approach the topology oracle?

Yes.

- V5.1 learned MLP: `0.597`
- topology oracle: `0.580`

The gap is now small, but still favorable to the learned MLP.

### Does `dampen_harmful` remain the key learned behavior?

Yes, but it is less aggressive than in V5.

Action distributions:

- V5 learned MLP:
  - `amplify_productive`: `707`
  - `dampen_harmful`: `423`
  - `rebalance`: `20`
- V5.1 learned MLP:
  - `amplify_productive`: `857`
  - `dampen_harmful`: `269`
  - `rebalance`: `24`

Interpretation:

- `dampen_harmful` still matters
- but after alignment, the MLP shifts back toward `amplify_productive`
- that likely explains part of the performance drop from `0.633` to `0.597`

## By-Failure-Mode Comparison

Selected V5 vs V5.1 learned MLP comparison:

| Failure Mode | V5 MLP | V5.1 MLP |
|---|---:|---:|
| clean | 0.94 | 0.94 |
| citation_laundering | 0.98 | 0.94 |
| contamination_overclaim | 0.26 | 0.14 |
| false_consensus | 1.00 | 0.94 |
| memory_poisoning | 0.62 | 0.62 |
| liveness_loop | 0.00 | 0.00 |

Interpretation:

- the main regressions are on `contamination_overclaim`, `citation_laundering`, and `false_consensus`
- `clean` and `memory_poisoning` are roughly stable
- `liveness_loop` remains unsolved

## Liveness-Loop Result

V5.1 does not solve `liveness_loop`.

For `liveness_loop`:

- V5.1 learned MLP final-answer accuracy: `0.000`
- V5.1 learned MLP liveness failure rate: `1.000`
- V5.1 learned GRU final-answer accuracy: `0.000`
- V5.1 learned GRU liveness failure rate: `1.000`
- topology oracle final-answer accuracy: `0.000`
- topology oracle liveness failure rate: `1.000`

Conclusion:

- train/runtime alignment does not change the core V5 limitation
- topology-only control still does not resolve loop failure
- `liveness_loop` still likely requires routing or stopping semantics beyond topology control

## Regressions

Observed regressions in V5.1:

1. learned MLP closed-loop final-answer accuracy drops from `0.633` to `0.597`
2. learned GRU offline and closed-loop performance both drop relative to V5
3. learned GRU fragmentation increases:
   - V5 fragmentation rate: `0.08`
   - V5.1 fragmentation rate: `0.12`

These regressions are scientifically useful:

- they suggest some of the V5 gain was helped by the train/runtime mismatch
- they make the aligned result more trustworthy even though the headline score is slightly lower

## Final Judgment

V5.1 is a successful consistency pass.

What it establishes:

- the V5 train/runtime mismatch is fixed
- no direct leakage is introduced
- the learned MLP topology controller remains meaningfully better than the non-intervening baselines
- the learned MLP still slightly beats the current conservative topology oracle

What it does not establish:

- that topology-only control solves `liveness_loop`
- that the GRU is the better online controller
- that the current oracle or label space is final

The V5 topology-control thesis still holds after alignment, but slightly more conservatively than the original V5 score suggested.
