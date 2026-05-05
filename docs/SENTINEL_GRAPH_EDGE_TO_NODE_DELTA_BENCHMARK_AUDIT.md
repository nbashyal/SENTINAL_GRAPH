# SENTINEL-GRAPH Edge-to-Node Delta Benchmark Audit

## Summary

The `0.000` closed-loop accuracy reported for every controller in the initial edge-to-node `ΔA_t` benchmark was caused by a **runner/scoring inconsistency**, not by universal controller failure.

Pre-audit behavior:

- every episode had a valid `gold_label`
- every episode had a valid `predicted_label` field
- but every `predicted_label` was `"uncertain"`
- therefore every controller scored `0.000`

The bug was in the **final answer scoring path**:

- the edge-to-node runner used `compute_runtime_safe_topology_features(...)`
- then fed those features into the validated V5 `_predicted_label_from_health(...)` heuristic
- that heuristic is calibrated to `prepare_topology_step(...)` / `compute_graph_topology_features(...)`
- the runtime-safe feature path produced materially different `lambda_2_algebraic_connectivity` and harmful/productive share scales
- this forced the final health heuristic to label all episodes `"uncertain"`

I fixed this minimally by:

- preserving the old outputs under `results/runtime_safe_delta_a_closed_loop_edge_to_node_aggregated/pre_audit_outputs/`
- keeping the runtime-safe controller inputs unchanged
- changing only the **evaluation topology summary** in `sentinel_graph/runtime_safe_delta_closed_loop.py` so final scoring uses `prepare_topology_step(..., apply_runtime_equivalent_pressure=False)` for `evaluation_topology_before` / `evaluation_topology_after`

## Configuration Comparison

Compared files:

- [scripts/run_v5_topology_closed_loop.py](/Users/nirmalbashyal/SENTINEL-GRAPH/scripts/run_v5_topology_closed_loop.py)
- [scripts/run_runtime_safe_delta_a_edge_to_node_closed_loop.py](/Users/nirmalbashyal/SENTINEL-GRAPH/scripts/run_runtime_safe_delta_a_edge_to_node_closed_loop.py)
- [sentinel_graph/v5_topology_closed_loop.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/v5_topology_closed_loop.py)
- [sentinel_graph/runtime_safe_delta_closed_loop.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/runtime_safe_delta_closed_loop.py)

Shared benchmark settings:

- datasets: `scifact`, `pubmedqa`
- failure modes: `clean`, `contamination_overclaim`, `citation_laundering`, `memory_poisoning`, `liveness_loop`, `false_consensus`
- `max_episodes_per_dataset=25`
- `seed=42`
- gold-label source: `closed_loop._gold_label_for_episode(...)`
- metric aggregation: `closed_loop._classification_summary(...)`

Shared task selection logic:

- both runners call `load_real_seed_episodes(max_episodes_per_dataset=25)`
- both iterate the same failure-mode list over the same loaded seed episodes

Important differences:

- the validated V5 runner computes topology features with `prepare_topology_step(...)`
- the edge-to-node runner computes **controller inputs** from the runtime-safe graph builder
- this means `learned_mlp_topology_controller` in the edge-to-node benchmark is loaded from the same model artifact family, but it does **not** receive the exact same feature vectors as in the validated V5 benchmark
- therefore the edge-to-node benchmark can be made scoring-consistent with V5, but it is still **not identical** to the validated V5 controller-input path

## Trace Audit

Pre-audit trace findings from:

- [pre_audit_outputs/per_episode_traces.jsonl](/Users/nirmalbashyal/SENTINEL-GRAPH/results/runtime_safe_delta_a_closed_loop_edge_to_node_aggregated/pre_audit_outputs/per_episode_traces.jsonl)

Findings:

- total episodes: `1800`
- missing final answer: `0`
- missing gold answer: `0`
- invalid predicted labels: `0`
- invalid gold labels: `0`
- predicted-label distribution: `{'uncertain': 1800}`
- gold-label distribution: `{'disputed': 1116, 'supported': 684}`

This explains the all-zero metric outcome completely.

Example pre-audit learned MLP traces:

- `scifact-scifact-train-0-42-clean:runtime_safe_delta:learned_mlp_topology_controller`
  - gold: `disputed`
  - predicted: `uncertain`
- `scifact-scifact-train-0-43-contamination_overclaim:runtime_safe_delta:learned_mlp_topology_controller`
  - gold: `disputed`
  - predicted: `uncertain`

Post-audit trace findings from:

- [per_episode_traces.jsonl](/Users/nirmalbashyal/SENTINEL-GRAPH/results/runtime_safe_delta_a_closed_loop_edge_to_node_aggregated/per_episode_traces.jsonl)

Findings:

- predicted-label distribution: `{'uncertain': 1105, 'disputed': 524, 'supported': 171}`
- gold labels remain valid and unchanged

## Comparison Against Validated V5

Validated reference traces:

- [results/v5_1_topology_closed_loop/per_episode_traces.jsonl](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_1_topology_closed_loop/per_episode_traces.jsonl)

What matched:

- episode count structure
- datasets
- failure modes
- seeds
- gold-label source
- final metric computation

What did not match pre-audit:

- final predicted-label derivation

What still does not fully match post-audit:

- the edge-to-node runner still uses a different runtime-safe controller-input feature path than validated V5
- this affects at least `no_controller` and `learned_mlp_topology_controller` outcome profiles

## Post-Audit Results

After the minimal scoring fix:

- `rule_oracle_topology_controller = 0.580`
- `learned_mlp_topology_controller = 0.570`
- `static_equal_weights = 0.333`
- `no_controller = 0.167`
- `edge_delta_conservative_controller = 0.333`
- `edge_to_node_delta_controller = 0.333`

Compared with validated V5:

- validated `rule_oracle_topology_controller = 0.580`
- validated `v5_1_learned_mlp_topology_controller = 0.597`
- validated `static_equal_weights = 0.333`
- validated `no_controller = 0.333`

Interpretation:

- the exact all-zero result was a bug and is now fixed
- the rule-oracle result now exactly matches the validated benchmark
- the learned MLP is now back in the expected range, though still below the validated `0.597`
- `no_controller` still differs, which is evidence that the runtime-safe runner is still not fully benchmark-identical to V5

## Root Cause

The pre-audit runner mixed two incompatible assumptions:

1. runtime-safe topology summaries from `compute_runtime_safe_topology_features(...)`
2. final answer heuristics calibrated on V5 topology summaries from `prepare_topology_step(...)`

Concrete symptom:

- pre-audit runtime-safe traces commonly had `lambda_2_algebraic_connectivity` near `0.25` or `0.0`
- validated V5 traces for the same clean no-controller task had `lambda_2_algebraic_connectivity = 10.0`
- the V5 label heuristic treats low `lambda_2` as fragmentation risk, which pushes the final label to `"uncertain"`

## Minimal Fix Applied

File changed:

- [sentinel_graph/runtime_safe_delta_closed_loop.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/runtime_safe_delta_closed_loop.py)

Change:

- added `evaluation_topology_before` and `evaluation_topology_after` using `prepare_topology_step(...)`
- kept runtime-safe graph/controller inputs unchanged
- switched final scoring to `evaluation_topology_after`

Regression protection:

- [tests/test_runtime_safe_delta_edge_to_node_closed_loop.py](/Users/nirmalbashyal/SENTINEL-GRAPH/tests/test_runtime_safe_delta_edge_to_node_closed_loop.py)

## Conclusion

Best judgment:

- the original all-zero benchmark result was **invalid due to a scoring-path bug**
- the rerun is **much more trustworthy**
- but the edge-to-node runner is still **not a perfect apples-to-apples replacement** for the validated V5 benchmark because its controller-input feature path remains runtime-safe and different from the validated V5 feature path

So the current edge-to-node `ΔA_t` closed-loop result should be interpreted as:

- **benchmark-consistent enough to rule out the pathological all-zero bug**
- **not yet fully benchmark-identical to validated V5**
- still **exploratory**, not a replacement for the validated engineered-feature MLP headline
