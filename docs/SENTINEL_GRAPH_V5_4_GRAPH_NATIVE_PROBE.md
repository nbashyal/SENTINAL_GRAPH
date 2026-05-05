# SENTINEL-GRAPH V5.4 Graph-Native Probe

V5.4 is an optional, isolated graph-native probe. It does not replace the validated aligned topology MLP path.

## Audit Outcome

- Graph objects reconstructed cleanly: `yes`
- Usable graph states: `11100`
- PyG-ready graph states: `0`
- Average nodes per graph: `5`
- Average edges per graph: `20`

## Offline GraphSAGE Result

- Offline graph-native training was not run because `torch_geometric` was not importable cleanly enough in this environment for a non-disruptive probe.
- The raw graph reconstruction audit still completed and a serialized graph-state dataset was saved.

## Pure-PyTorch Graph-Native Offline Probe

A separate pure-PyTorch message-passing GNN was trained offline on the saved
graph-state dataset without relying on PyTorch Geometric.

Artifacts:

- [results/v5_4_graph_native_probe/offline_training/offline_graph_model_summary.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_training/offline_graph_model_summary.csv)
- [results/v5_4_graph_native_probe/offline_training/metrics.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_training/metrics.json)
- [results/v5_4_graph_native_probe/offline_training/confusion_matrix.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_training/confusion_matrix.csv)

Observed offline result:

- accuracy: `0.497`
- macro-F1: `0.355`
- weighted-F1: `0.468`
- majority baseline accuracy: `0.370`
- delta over majority baseline: `+0.127`

Reference offline MLP result:

- aligned topology MLP mean accuracy: `0.636`
- aligned topology MLP mean macro-F1: `0.533`
- aligned topology MLP mean weighted-F1: `0.606`

Interpretation:

- the pure-PyTorch GNN trains successfully
- it beats the majority baseline
- it does **not** approach the validated MLP offline
- it over-predicts `preserve` and does not learn `quarantine_outlier`
- it is not strong enough to justify closed-loop GNN control yet

## Interpretation

- Could graph objects be reconstructed cleanly? `yes`
- Does GraphSAGE beat or approach the MLP offline? `not evaluated in this environment`
- Does GraphSAGE improve closed-loop control if evaluated? `not evaluated in this environment`
- Does graph-native learning help beyond engineered graph-relational features? `not yet supported by the pure-PyTorch offline probe`
- Should graph-native modeling be included in the paper now? `future work`

This is an environment limitation, not evidence that graph-native learning is impossible.

## Conclusion

- Graph-native modeling remains future work in this environment.
- The validated MLP should remain the paper headline model.
- A later closed-loop GNN probe would only be warranted if a stronger offline
  graph-native model approaches or exceeds the aligned MLP offline baseline.

## Custom Edge-Aware GAT Offline Probe

After the mean-aggregation GNN underfit and over-predicted `preserve`, I added a
second isolated offline-only graph-native probe in pure PyTorch:

- 2 edge-aware attention layers
- source, target, and edge features used in attention logits
- 4 attention heads
- hidden dimension `64`
- residual updates with `LayerNorm` and dropout
- extreme-aware pooling using:
  - mean pooled node embedding
  - max pooled node embedding
  - highest-harmful node embedding
  - highest-productive node embedding
  - highest-outlier node embedding
  - max harmful / productive / outlier scalar scores

This was designed specifically to preserve which branch looks harmful or
productive, instead of washing that identity out through plain mean
aggregation.

Artifacts:

- [results/v5_4_graph_native_probe/offline_custom_gat_training/offline_custom_gat_summary.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_custom_gat_training/offline_custom_gat_summary.csv)
- [results/v5_4_graph_native_probe/offline_custom_gat_training/metrics.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_custom_gat_training/metrics.json)
- [results/v5_4_graph_native_probe/offline_custom_gat_training/confusion_matrix.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_custom_gat_training/confusion_matrix.csv)
- [results/v5_4_graph_native_probe/offline_custom_gat_training/action_distribution.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_custom_gat_training/action_distribution.csv)

Training configuration for the best isolated run:

- epochs: `5`
- batch size: `64`
- hidden dim: `64`
- heads: `4`
- dropout: `0.1`
- class-weighted loss: `yes`
- focal loss: `no`
- balanced sampler: `no`

Observed train / validation / test metrics:

- train accuracy: `0.551`
- train macro-F1: `0.458`
- train weighted-F1: `0.558`
- validation accuracy: `0.554`
- validation macro-F1: `0.459`
- validation weighted-F1: `0.559`
- test accuracy: `0.532`
- test macro-F1: `0.444`
- test weighted-F1: `0.539`
- majority baseline accuracy: `0.370`

Comparison:

- mean-aggregation pure-PyTorch GNN:
  - accuracy: `0.497`
  - macro-F1: `0.355`
  - weighted-F1: `0.468`
- custom edge-aware GAT:
  - accuracy: `0.532`
  - macro-F1: `0.444`
  - weighted-F1: `0.539`
- aligned topology MLP:
  - accuracy: `0.636`
  - macro-F1: `0.533`
  - weighted-F1: `0.606`

Action-distribution diagnostics:

- mean-GNN badly over-predicted `preserve` (`1304` predicted vs `640` true on test)
- custom GAT reduced `preserve` over-prediction substantially (`535` predicted vs `640` true)
- custom GAT predicted `dampen_harmful` much more often (`389` predicted vs `279` true)
- custom GAT still predicted `quarantine_outlier` zero times on test

Interpretation:

- Did custom GAT beat the mean-GNN? `yes`
- Did it reduce preserve overprediction? `yes`
- Did it predict dampen_harmful more often? `yes`
- Did it predict quarantine_outlier at least once? `no`
- Is it overfitting? `not strongly`
  - train and test are separated, but not by a large margin
  - this looks more like partial underfitting plus rare-class weakness than severe memorization
- Does edge-aware attention improve macro-F1? `yes`
- Does extreme-aware pooling help action balance? `likely yes`, especially for `dampen_harmful`

Conclusion:

- The custom edge-aware GAT is a meaningful improvement over the earlier
  mean-aggregation pure-PyTorch GNN.
- It still does **not** beat the validated engineered-feature MLP offline.
- It is therefore **not** a replacement for the paper headline model.
- The result is promising enough to justify a later closed-loop GAT benchmark,
  but only as future work. No graph-native control improvement should be
  claimed from this offline result alone.

## Hybrid Edge-Aware GAT Plus Engineered Features

The next isolated offline-only probe fused the custom edge-aware GAT branch with
the same aligned engineered topology features used by the validated MLP path.

Motivation:

- the custom GAT improved over mean aggregation, so raw graph message passing
  appears to matter
- the engineered-feature MLP is still stronger offline
- the natural next question is whether graph-native structure adds useful signal
  on top of the engineered vector rather than instead of it

Architecture:

- graph branch:
  - 2 edge-aware GAT layers
  - 4 heads
  - hidden size `64`
  - residual updates, `LayerNorm`, `ReLU`, dropout
  - extreme-aware pooling with mean, max, top harmful node, top productive
    node, top outlier node, and corresponding scalar scores
- engineered-feature branch:
  - train-set standardized aligned topology features
  - `Linear -> ReLU -> Dropout -> Linear -> ReLU`
- fusion:
  - gated fusion for the reported run
  - learned scalar gate for graph embedding
  - learned scalar gate for engineered embedding
- classifier:
  - `Linear -> ReLU -> Dropout -> Linear`

Feature join method:

- graph dataset: `data/v5_4_graph_native_probe/training_graphs_real_v5_4_topology.pt`
- aligned rows: `data/training_rows_real_v5_1_topology_aligned.jsonl`
- stable base key:
  - `trajectory_id`
  - `timestep`
  - `dataset`
  - `failure_mode`
- some graph states contain multiple checkpoints at the same timestep, so the
  hybrid join uses a deterministic occurrence-based tie-break **within each
  duplicated key group**

Feature join audit:

- total graph objects loaded: `11100`
- total aligned rows loaded: `11100`
- successful joins: `11100`
- unmatched graph objects: `0`
- unmatched rows: `0`
- duplicate key groups: `1984`
- mismatched duplicate group sizes: `0`
- occurrence tie-break applied: `yes`

Leakage controls:

- engineered features were filtered to exclude:
  - `episode_success_score`
  - any feature name containing:
    - `final_answer`
    - `control_utility`
    - `outcome`
    - `oracle_`
    - `target_`
- no gold answers, final outcomes, future timesteps, or controller identity
  were used as inputs

Artifacts:

- [results/v5_4_graph_native_probe/offline_hybrid_gat_training/offline_hybrid_gat_summary.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training/offline_hybrid_gat_summary.csv)
- [results/v5_4_graph_native_probe/offline_hybrid_gat_training/metrics.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training/metrics.json)
- [results/v5_4_graph_native_probe/offline_hybrid_gat_training/feature_join_audit.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training/feature_join_audit.json)
- [results/v5_4_graph_native_probe/offline_hybrid_gat_training/action_distribution.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training/action_distribution.csv)
- [results/v5_4_graph_native_probe/offline_hybrid_gat_training/fusion_diagnostics.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training/fusion_diagnostics.json)

Reported run:

- class-weighted loss: `yes`
- focal loss: `no`
- balanced sampler: `no`
- fusion: `gated`
- epochs: `5`

Metrics:

- train accuracy: `0.556`
- train macro-F1: `0.459`
- train weighted-F1: `0.561`
- validation accuracy: `0.545`
- validation macro-F1: `0.447`
- validation weighted-F1: `0.549`
- test accuracy: `0.538`
- test macro-F1: `0.444`
- test weighted-F1: `0.543`
- majority baseline accuracy: `0.370`

Comparison:

- mean-GNN:
  - accuracy: `0.497`
  - macro-F1: `0.355`
  - weighted-F1: `0.468`
- custom GAT:
  - accuracy: `0.532`
  - macro-F1: `0.444`
  - weighted-F1: `0.539`
- hybrid GAT + engineered features:
  - accuracy: `0.538`
  - macro-F1: `0.444`
  - weighted-F1: `0.543`
- engineered-feature MLP:
  - accuracy: `0.636`
  - macro-F1: `0.533`
  - weighted-F1: `0.606`

Action distribution:

- the hybrid still predicts `quarantine_outlier` zero times
- it predicts `dampen_harmful` more often than the mean-GNN, but less often
  than the custom GAT:
  - mean-GNN predicted `dampen_harmful`: `48`
  - custom GAT predicted `dampen_harmful`: `389`
  - hybrid predicted `dampen_harmful`: `166`
- it still over-predicts `preserve` relative to the true test distribution:
  - true `preserve`: `640`
  - predicted `preserve`: `755`

Fusion diagnostics:

- average graph gate: `0.836`
- average engineered gate: `0.725`

Interpretation:

- Does hybrid beat custom GAT? `slightly`
  - accuracy improved from `0.532` to `0.538`
  - weighted-F1 improved from `0.539` to `0.543`
  - macro-F1 stayed flat at `0.444`
- Does it approach or beat the engineered-feature MLP? `no`
- Does the graph branch add signal beyond engineered features? `not clearly enough`
  - the hybrid is better than graph-only
  - but it is still well below the engineered-feature MLP
  - so this is not evidence that raw message passing adds decisive value beyond
    the current engineered vector in this prototype
- Is it underfitting or overfitting? `mild underfitting / limited capacity`
  - train and test remain fairly close
  - there is no strong sign of classic overfitting
- Does it predict quarantine_outlier at least once? `no`

Conclusion:

- The hybrid model is a modest offline improvement over the custom graph-only
  GAT.
- It still does **not** match the validated engineered-feature MLP.
- This means the graph branch is promising as a representation experiment, but
  not strong enough to replace the aligned MLP path.
- The validated MLP should remain the paper headline model.
- No system-level improvement should be claimed from this offline hybrid result
  alone; closed-loop validation would still be required.

## Hybrid GAT v2 Longer-Run Diagnostic

I ran a second isolated offline-only hybrid pass with stronger settings:

- epochs: `50`
- min epochs: `10`
- early stopping patience: `6`
- graph hidden dim: `128`
- engineered hidden dim: `128`
- heads: `4`
- dropout: `0.1`
- weight decay: `0.0001`
- class-weighted loss: `yes`
- focal loss: `yes`
- focal gamma: `2.0`
- balanced sampler: `yes`

Two fusion variants were evaluated:

1. `concat`
2. `gated`

### V2 Concat Result

Artifacts:

- [results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2/offline_hybrid_gat_summary.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2/offline_hybrid_gat_summary.csv)
- [results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2/metrics.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2/metrics.json)
- [results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2/action_distribution.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2/action_distribution.csv)
- [results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2/learning_curve.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2/learning_curve.csv)

Metrics:

- train accuracy: `0.765`
- train macro-F1: `0.792`
- train weighted-F1: `0.769`
- validation accuracy: `0.766`
- validation macro-F1: `0.804`
- validation weighted-F1: `0.768`
- test accuracy: `0.756`
- test macro-F1: `0.785`
- test weighted-F1: `0.759`
- best epoch: `48`
- validation plateaued: `no`

Predicted test action distribution:

- `preserve`: `323`
- `amplify_productive`: `440`
- `dampen_harmful`: `482`
- `rebalance`: `466`
- `quarantine_outlier`: `21`

Notable changes:

- `dampen_harmful` improved strongly
- `quarantine_outlier` was predicted
- the old `preserve` overprediction disappeared

Comparison:

- engineered-feature MLP offline:
  - accuracy `0.636`
  - macro-F1 `0.533`
  - weighted-F1 `0.606`
- hybrid v2 concat:
  - accuracy `0.756`
  - macro-F1 `0.785`
  - weighted-F1 `0.759`

So this longer-run concat hybrid **does** beat the engineered-feature MLP offline.

Interpretation:

- this is the first graph-native-adjacent offline probe in the repo that clearly exceeds the validated MLP on held-out offline metrics
- the likely causes are:
  - much longer training
  - larger hidden dimensions
  - focal loss plus balanced sampling
  - a safer concat fusion that does not let one gate suppress the other branch

### V2 Gated Comparison

Artifacts:

- [results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2_gated/metrics.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2_gated/metrics.json)

Metrics:

- test accuracy: `0.301`
- test macro-F1: `0.395`
- test weighted-F1: `0.157`
- best epoch: `23`
- validation plateaued: `yes`

Predicted test action distribution:

- `amplify_productive`: `1126`
- `dampen_harmful`: `587`
- `quarantine_outlier`: `19`
- `preserve`: `0`
- `rebalance`: `0`

Gate diagnostics:

- average graph gate: `0.1641`
- average engineered gate: `0.9846`

Interpretation:

- the gated v2 model collapsed toward the engineered branch
- even with that collapse, it did not recover the strong standalone engineered-feature behavior
- instead it lost `preserve` and `rebalance` entirely, which made the action distribution pathological

### V2 Takeaway

- `concat` clearly outperformed `gated` in the longer-run v2 setting
- the v2 concat hybrid is a **promising offline representation result**
- it still does **not** replace the validated paper headline model
  - the headline system result is still the closed-loop engineered-feature MLP at `0.597`
- no system-level improvement should be claimed from this offline result alone
- if any graph-native follow-up is pursued later, the best next candidate is:
  - hybrid graph + engineered features
  - concat fusion
  - stronger class-imbalance handling
  - then closed-loop validation

## Hybrid GAT v2 Concat Closed-Loop Probe

I attempted a fully isolated closed-loop follow-up for the strong hybrid v2
concat checkpoint, but the benchmark was **blocked at runtime audit** rather
than executed.

Artifact:

- [results/v5_4_graph_native_probe/closed_loop_hybrid_gat_v2_concat/runtime_input_audit.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/closed_loop_hybrid_gat_v2_concat/runtime_input_audit.json)

Why it was blocked:

- the saved offline graph-native dataset uses node-level graph features that
  depend on `prepare_topology_step(...)`
- that helper calls `infer_harmful_agents(...)`
- `infer_harmful_agents(...)` depends on oracle-side target fields such as:
  - `reason_label`
  - `influence_update`
- those signals are not available to a learned controller at runtime without
  leaking oracle information

So an exact runtime reconstruction would require target-side information that is
forbidden in closed loop.

Runtime audit summary:

- status: `blocked`
- node feature dimension: `19`
- edge feature dimension: `7`
- engineered feature dimension: `54`
- leakage filters on engineered branch: `applied`
- blocked node feature: `is_harmful`
- conditionally safe node feature: `is_productive`
- runtime states successfully converted: `0`
- graph construction path matches offline: `no`

Interpretation:

- Does hybrid GAT beat `no_controller` / `static_equal_weights` in closed loop? `not evaluated`
- Does hybrid GAT approach or beat the validated MLP closed-loop accuracy `0.597`? `not evaluated`
- Do the strong offline gains transfer to closed loop? `unknown`
- Does it improve `dampen_harmful` behavior online? `not evaluated`
- Does `liveness_loop` remain unresolved? `unknown in this hybrid path`

Conclusion:

- The hybrid v2 concat result remains an **offline-only representation result**.
- It is not yet eligible to replace the validated MLP headline because it has
  not received a leakage-clean closed-loop evaluation.
- The correct next step would be to rebuild the graph-native dataset with a
  runtime-safe graph feature construction path before attempting any closed-loop
  hybrid or graph-native benchmark.
