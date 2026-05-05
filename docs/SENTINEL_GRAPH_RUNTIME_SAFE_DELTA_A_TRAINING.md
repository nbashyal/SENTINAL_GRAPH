# SENTINEL-GRAPH Runtime-Safe ΔA_t Offline Training

## Scope

This pass trains pure-PyTorch offline models on the runtime-safe graph dataset:

- `data/runtime_safe_graphs_topology.jsonl`

It does **not** modify the validated engineered-feature MLP path and does **not** run any closed-loop controller.

## Setup

Implemented files:

- [sentinel_graph/runtime_safe_delta_model.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/runtime_safe_delta_model.py)
- [scripts/train_runtime_safe_delta_a.py](/Users/nirmalbashyal/SENTINEL-GRAPH/scripts/train_runtime_safe_delta_a.py)
- [tests/test_runtime_safe_delta_a.py](/Users/nirmalbashyal/SENTINEL-GRAPH/tests/test_runtime_safe_delta_a.py)

Outputs:

- `results/runtime_safe_delta_a_training/`

Training used:

- task: `multitask`
- trajectory-aware split
- hidden dim: `128`
- heads: `4`
- dropout: `0.1`
- weight decay: `1e-4`
- class-weighted loss: on
- focal loss: on
- balanced sampler: on

Split sizes:

- train: `1435` trajectories / `7643` graph states
- val: `307` trajectories / `1716` graph states
- test: `308` trajectories / `1741` graph states

## What was trained

### Edge-level ΔA_t classifier

Task:

- for each directed edge, predict:
  - `decrease`
  - `preserve`
  - `increase`

### Node-level influence classifier

Task:

- for each node, predict:
  - `dampen`
  - `preserve`
  - `amplify`
  - `quarantine`

### Multi-task setup

The implemented run shared one edge-aware GAT encoder and optimized both:

- edge classification loss
- node classification loss

## Results

### Edge task

Test metrics:

- accuracy: `0.134`
- macro-F1: `0.158`
- weighted-F1: `0.044`
- majority baseline accuracy: `0.837`
- non-preserve recall proxy: `0.236`

Per-class F1:

- `decrease`: `0.336`
- `preserve`: `0.001`
- `increase`: `0.135`

Interpretation:

- edge-level prediction is technically feasible
- but this first model is not competitive with the preserve-heavy majority baseline
- the model mostly fails by almost never recovering the dominant `preserve` class

### Node task

Test metrics:

- accuracy: `0.094`
- macro-F1: `0.241`
- weighted-F1: `0.026`
- majority baseline accuracy: `0.885`
- non-preserve recall proxy: `0.321`

Per-class F1:

- `dampen`: `0.169`
- `preserve`: `0.0`
- `amplify`: `0.119`
- `quarantine`: `0.675`

Interpretation:

- node-level prediction is also technically feasible
- but the current model strongly underperforms the preserve-heavy majority baseline
- the clearest positive signal is that `quarantine` is recoverable offline when it appears

## Learning behavior

The saved learning curve shows steady but limited improvement through epoch 12:

- edge validation macro-F1 rose from `0.147` to `0.160`
- node validation macro-F1 rose from `0.017` to `0.224`

This suggests the model is learning something real, but the current objective and architecture are not yet aligned with the heavy preserve imbalance.

## Are labels too imbalanced?

Yes.

The dataset audit already showed:

- node non-preserve fraction: `0.113`
- edge non-preserve fraction: `0.163`

That means:

- node `preserve` dominates
- edge `preserve` dominates even more strongly

The current model responded by overpredicting non-preserve actions:

- edge predictions were almost all `decrease` or `increase`
- node predictions were almost all `amplify`, `dampen`, or `quarantine`

So the present combination of:

- class weighting
- focal loss
- balanced sampling

overcorrected away from `preserve`.

## Direct answers

### Is edge-level ΔA_t prediction feasible?

Yes, structurally.

The runtime-safe dataset supports it cleanly, and the model can recover some `decrease` and `increase` behavior.

### Is node-level influence prediction feasible?

Yes, structurally.

The dataset supports it, and the model can learn meaningful non-preserve classes, especially `quarantine`.

### Does the model beat majority baseline?

No.

Neither the edge task nor the node task beats the preserve-heavy majority baseline in this first run.

### Does it recover non-preserve edge updates?

Partially.

It does recover `decrease` better than `increase`, but it almost completely misses `preserve`.

### Does it recover node dampen / amplify / quarantine?

Partially.

- `quarantine` is the strongest node class
- `dampen` and `amplify` are learned weakly
- `preserve` collapses

### Is this ready for closed-loop ΔA control later?

Not yet.

The current offline model is useful as a feasibility probe, but it is not stable enough to justify applying predicted deltas in closed loop.

## Recommended next architecture

The next offline delta model should likely:

1. treat `preserve` calibration more carefully
2. avoid overcorrecting with aggressive balanced sampling
3. consider separate edge-only and node-only training runs instead of immediate multitask coupling
4. consider a two-stage formulation:
   - stage 1: binary `preserve` vs `non-preserve`
   - stage 2: conditional subtype prediction
5. consider cost-sensitive objectives targeted at:
   - `decrease` recall
   - `increase` recall
   - `quarantine` precision

## Bottom line

This pass shows that runtime-safe graph-native `ΔA_t` supervision is now available and trainable offline.

It does **not** yet justify a closed-loop delta controller.

The next step, if pursued, should be a more conservative offline delta architecture focused on preserving the dominant `preserve` calibration while still recovering meaningful `decrease`, `increase`, `dampen`, and `quarantine` updates.

## Calibration Sweep

An additional calibration-only sweep was run under:

- `results/runtime_safe_delta_a_training/calibrated_runs/`

Runs:

- edge-only
  - `edge_only_ce`
  - `edge_only_weighted_ce`
  - `edge_only_focal`
  - `edge_only_weighted_focal`
- node-only
  - `node_only_ce`
  - `node_only_weighted_ce`
  - `node_only_focal`
  - `node_only_weighted_focal`

Important setup:

- no balanced sampler
- same trajectory-aware split
- same hidden size and encoder shape

### Headline result

The best calibrated setting for both tasks was:

- class-weighted cross entropy
- no focal loss
- no balanced sampler

That is:

- best edge model: `edge_only_weighted_ce`
- best node model: `node_only_weighted_ce`

### Edge calibration results

#### `edge_only_ce`

- test accuracy: `0.837`
- macro-F1: `0.304`
- weighted-F1: `0.763`
- predicted preserve rate: `1.000`
- preserve recall: `1.000`
- non-preserve recall: `0.000`

Interpretation:

- this is the trivial all-preserve solution
- perfectly calibrated for the majority class
- useless for non-preserve recovery

#### `edge_only_weighted_ce`

- test accuracy: `0.757`
- macro-F1: `0.587`
- weighted-F1: `0.789`
- true preserve rate: `0.837`
- predicted preserve rate: `0.677`
- calibration gap: `0.160`
- preserve recall: `0.772`
- non-preserve recall: `0.811`
- non-preserve precision: `0.410`
- `decrease` recall: `0.795`
- `increase` recall: `0.482`

Interpretation:

- this is the strongest balanced edge model
- it gives up some raw accuracy relative to the majority classifier
- but it meaningfully recovers both preserve and non-preserve behavior

#### `edge_only_focal`

- effectively collapsed to the same all-preserve solution as plain CE

#### `edge_only_weighted_focal`

- test accuracy: `0.134`
- macro-F1: `0.152`
- weighted-F1: `0.041`
- predicted preserve rate: `0.000`
- preserve recall: `0.000`

Interpretation:

- weighted focal without the sampler still overcorrects badly

### Node calibration results

#### `node_only_ce`

- test accuracy: `0.885`
- macro-F1: `0.235`
- weighted-F1: `0.832`
- predicted preserve rate: `1.000`
- preserve recall: `1.000`
- non-preserve recall: `0.000`

Interpretation:

- again, this is the trivial all-preserve solution

#### `node_only_weighted_ce`

- test accuracy: `0.647`
- macro-F1: `0.475`
- weighted-F1: `0.722`
- true preserve rate: `0.885`
- predicted preserve rate: `0.574`
- calibration gap: `0.311`
- preserve recall: `0.638`
- non-preserve recall: `0.914`
- non-preserve precision: `0.246`
- `dampen` recall: `0.754`
- `amplify` recall: `0.598`
- `quarantine` recall: `0.875`

Interpretation:

- this is the strongest balanced node model
- calibration is less clean than the edge model
- but it is clearly better than the degenerate preserve-only setting

#### `node_only_focal`

- collapsed to the same all-preserve solution as plain CE

#### `node_only_weighted_focal`

- test accuracy: `0.091`
- macro-F1: `0.211`
- weighted-F1: `0.024`
- predicted preserve rate: `0.000`
- preserve recall: `0.000`

Interpretation:

- weighted focal again overcorrects toward non-preserve classes

### Sweep conclusion

The calibration sweep changes the interpretation of the first delta run:

- the runtime-safe `ΔA_t` formulation itself is not the main problem
- the main problem was the training recipe
- balanced sampling and focal loss were too aggressive for this preserve-heavy label space

The current best offline settings are:

- edge: `edge_only_weighted_ce`
- node: `node_only_weighted_ce`

### Is two-stage modeling needed?

Not strictly as the immediate next step.

A single-stage weighted CE model already gives a usable calibrated baseline for both edge-only and node-only prediction.

That said, two-stage modeling remains a reasonable next refinement if later work needs:

- better preserve calibration
- better non-preserve precision
- cleaner subtype separation among non-preserve actions

## Conservative closed-loop edge ΔA_t controller

An isolated runtime-safe closed-loop probe was also implemented under:

- `results/runtime_safe_delta_a_closed_loop_edge_conservative/`

This pass intentionally used the already-trained calibrated edge-only model:

- `results/runtime_safe_delta_a_training/calibrated_runs/edge_only_weighted_ce`

It did **not** retrain the model and did **not** modify the validated engineered-feature MLP controller.

### Runtime-safety status

The runtime input audit passed:

- runtime-safe graph reconstruction: `yes`
- node feature dimension: `30`
- edge feature dimension: `19`
- forbidden fields used: `none`
- model checkpoint/config loaded: `yes`

Saved audit:

- `results/runtime_safe_delta_a_closed_loop_edge_conservative/runtime_input_audit.json`

### Conservative update policy

The controller predicted edge labels:

- `decrease`
- `preserve`
- `increase`

It then mapped them to conservative updates:

- `preserve -> 0`
- `decrease -> -0.05`
- `increase -> +0.05`

But a non-preserve update was only applied if it passed all runtime checks:

- confidence threshold: `0.65`
- top-k changed edges per step: `4`
- total absolute delta cap per step: `0.20`
- weight clipping to `[0, 1]`
- renormalization enabled
- all-zero prevention enabled
- fragmentation prevention enabled
- dominant-agent-ratio cap: `0.80`

### Closed-loop result

Headline metrics for `edge_delta_conservative_controller`:

- episodes: `300`
- final-answer accuracy: `0.000`
- liveness failure rate: `0.167`
- average messages: `0.000`
- raw non-preserve prediction fraction: `0.201`
- applied non-preserve update fraction: `0.000`
- average edges changed per step: `0.000`
- mean absolute edge delta: `0.000`
- confidence-threshold block rate: `0.205`
- top-k block rate: `0.000`
- clipping rate: `0.143`
- normalization failures: `0`

Comparison controllers in the same isolated benchmark also landed at `0.000` final-answer accuracy, including:

- `no_controller`
- `static_equal_weights`
- `rule_oracle_topology_controller`
- `learned_mlp_topology_controller`

So this isolated runtime-safe benchmark should **not** be interpreted as replacing the validated V5.1 topology benchmark. The validated paper headline remains:

- engineered-feature MLP topology controller closed-loop accuracy: `0.597`

### What happened

The controller was safe, but effectively inert.

- It produced non-preserve raw predictions at a nontrivial rate (`20.1%` of raw edge predictions).
- But almost all candidate non-preserve updates were blocked before application.
- In practice, the confidence threshold alone blocked nearly all non-preserve actions.
- Top-k and total-delta constraints were not the main bottleneck in this run.

This means the safety layer successfully prevented over-intervention, but it prevented meaningful intervention almost entirely.

### By-failure-mode behavior

The conservative edge controller did **not** improve any failure mode in this isolated benchmark.

Examples:

- `citation_laundering`
  - raw non-preserve prediction fraction: `0.295`
  - applied non-preserve update fraction: `0.000`
- `false_consensus`
  - raw non-preserve prediction fraction: `0.198`
  - applied non-preserve update fraction: `0.000`
- `liveness_loop`
  - final-answer accuracy: `0.000`
  - liveness failure rate: `1.000`

So:

- `citation_laundering`: no improvement
- `false_consensus`: no improvement
- `liveness_loop`: still unresolved

### Direct answers

#### Does the edge ΔA_t controller beat `no_controller` or `static_equal_weights`?

No.

In this conservative isolated benchmark, all controllers ended at `0.000` final-answer accuracy.

#### Does it approach or beat the validated MLP at `0.597`?

No.

It does not approach the validated headline result, and this benchmark should not be treated as the new main comparison path.

#### Does runtime update regularization prevent over-intervention?

Yes, but too strongly.

The controller stayed within valid graph constraints and avoided degenerate weights, but this came at the cost of applying essentially no non-preserve updates.

#### Does it improve `citation_laundering` or `false_consensus`?

No.

It generated raw non-preserve predictions in those failure modes, but the conservative safety projection blocked them before they changed the graph.

#### Does `liveness_loop` remain unresolved?

Yes.

`liveness_loop` still shows:

- final-answer accuracy: `0.000`
- liveness failure rate: `1.000`

#### Does offline ΔA_t performance transfer to closed loop?

Not in this first conservative runtime pass.

The calibrated edge model looked promising offline, but the closed-loop safety layer suppressed nearly all actions, so the offline gains did not transfer.

#### Should ΔA_t become a main result or remain future work?

It should remain future work.

The current result is valuable because it proves:

- runtime-safe graph reconstruction is possible
- runtime-safe edge prediction is possible
- conservative projection prevents unsafe graph updates

But it does **not** yet support a competitive closed-loop `ΔA_t` claim.

### Bottom line for ΔA_t

The runtime-safe edge-`ΔA_t` path is now technically in place, but the first conservative closed-loop controller is too inert to compete with the validated topology-action MLP.

The most likely next step, if this direction is pursued later, is not a new loss term. It is better runtime calibration:

- lower-confidence action analysis
- calibrated preserve / non-preserve thresholds
- smaller or context-dependent `eta`
- possibly a staged policy that first decides whether any update should be applied at all

Until then, the `ΔA_t` controller should be treated as an offline-to-online gap result rather than a headline system result.

## Runtime threshold sweep for conservative edge ΔA_t control

To test whether the first closed-loop runtime wrapper was simply too conservative, an isolated threshold/update sweep was run under:

- `results/runtime_safe_delta_a_closed_loop_edge_threshold_sweep/`

This sweep reused the same calibrated edge-only weighted-CE model:

- `results/runtime_safe_delta_a_training/calibrated_runs/edge_only_weighted_ce`

No retraining was performed. Only runtime/update safety parameters were changed.

### Why the first controller was inert

The original conservative wrapper used:

- confidence threshold: `0.65`
- `eta = 0.05`
- top-k changed edges per step: `4`

That setting produced:

- raw non-preserve prediction fraction: `0.201`
- applied non-preserve update fraction: `0.000`

So the model was generating non-preserve suggestions, but the confidence gate blocked essentially all of them before they reached the graph.

### Sweep grid

The reduced sweep used seven settings:

1. `threshold=0.40`, `eta=0.03`, `top_k=4`
2. `threshold=0.40`, `eta=0.05`, `top_k=4`
3. `threshold=0.50`, `eta=0.05`, `top_k=4`
4. `threshold=0.50`, `eta=0.10`, `top_k=4`
5. `threshold=0.60`, `eta=0.05`, `top_k=4`
6. `threshold=0.40`, `eta=0.05`, `top_k=2`
7. `threshold=0.40`, `eta=0.05`, `top_k=6`

Fixed safety settings:

- `max_total_abs_delta_per_step = 0.20`
- weight clipping to `[0, 1]`
- renormalization enabled
- all-zero prevention enabled
- fragmentation prevention enabled

### Did lowering the threshold allow updates?

Yes.

The most permissive settings activated updates substantially:

- `thr040_eta003_k4`
  - applied non-preserve update fraction: `0.129`
  - average edges changed per step: `2.579`
- `thr040_eta005_k4`
  - applied non-preserve update fraction: `0.129`
  - average edges changed per step: `2.579`
- `thr040_eta005_k6`
  - applied non-preserve update fraction: `0.129`
  - average edges changed per step: `2.579`

By contrast:

- `thr060_eta005_k4`
  - applied non-preserve update fraction: `0.000`
  - average edges changed per step: `0.000`

So the main bottleneck in the inert controller was indeed the confidence threshold.

### Which parameter controlled activation most?

The ordering was:

1. confidence threshold
2. top-k cap
3. `eta`

Observed pattern:

- lowering threshold from `0.60` to `0.40` was the biggest activation change
- reducing top-k from `4` to `2` reduced update rate materially
- increasing `eta` mostly mattered through the total-delta cap, because larger deltas reduce how many updates fit under the same `0.20` step budget

Examples:

- `thr040_eta005_k4`
  - confidence-threshold block rate: `0.010`
  - top-k block rate: `0.064`
  - total-delta-cap block rate: `0.000`
- `thr050_eta010_k4`
  - confidence-threshold block rate: `0.153`
  - top-k block rate: `0.006`
  - total-delta-cap block rate: `0.018`

### Best settings

Using the sweep selection summary:

- best accuracy setting:
  - `thr040_eta003_k4`
- best safe-active setting:
  - `thr040_eta005_k2`
- most conservative setting that still applied updates:
  - `thr050_eta010_k4`

Key metrics:

#### `thr040_eta003_k4`

- final-answer accuracy: `0.000`
- applied non-preserve update fraction: `0.129`
- average edges changed per step: `2.579`
- mean absolute edge delta: `0.022`
- clipping rate: `0.031`
- normalization failures: `0`

#### `thr040_eta005_k2`

- final-answer accuracy: `0.000`
- applied non-preserve update fraction: `0.072`
- average edges changed per step: `1.439`
- mean absolute edge delta: `0.037`
- clipping rate: `0.031`
- normalization failures: `0`

#### `thr050_eta010_k4`

- final-answer accuracy: `0.000`
- applied non-preserve update fraction: `0.028`
- average edges changed per step: `0.565`
- mean absolute edge delta: `0.030`
- clipping rate: `0.096`
- normalization failures: `0`

### Safety diagnostics

The sweep did show that active runtime updates can be applied safely:

- no normalization failures in any setting
- no invalid or all-zero influence states observed
- no NaN weight incidents observed

But the active settings did not translate into useful task-level behavior.

### Closed-loop comparison

No sweep setting improved over the baselines in this isolated benchmark.

For every tested threshold setting:

- `edge_delta_conservative_controller` final-answer accuracy: `0.000`
- `no_controller` final-answer accuracy: `0.000`
- `static_equal_weights` final-answer accuracy: `0.000`
- `rule_oracle_topology_controller` final-answer accuracy: `0.000`
- `learned_mlp_topology_controller` final-answer accuracy: `0.000`

So:

- no setting beat `no_controller`
- no setting beat `static_equal_weights`
- no setting approached the validated engineered-feature MLP headline at `0.597`

This also means the isolated runtime-safe benchmark still should not replace the validated topology-control benchmark.

### Failure-mode behavior

No setting improved the benchmark’s task outcome for:

- `citation_laundering`
- `false_consensus`
- `liveness_loop`

However, the sweep did show where activation is easiest:

- `liveness_loop` generated the largest raw non-preserve prediction rates
- `citation_laundering` also triggered frequent non-preserve suggestions

Examples:

#### `thr040_eta005_k4`

- `citation_laundering`
  - applied non-preserve update fraction: `0.195`
  - average edges changed per step: `3.895`
- `false_consensus`
  - applied non-preserve update fraction: `0.135`
  - average edges changed per step: `2.690`
- `liveness_loop`
  - applied non-preserve update fraction: `0.153`
  - average edges changed per step: `3.055`

Even with those active interventions, final-answer accuracy remained `0.000` in this isolated benchmark, and:

- `liveness_loop` remained unresolved

### What the sweep actually shows

This sweep changes the interpretation of the first conservative controller:

- the original wrapper was indeed too conservative
- lower thresholds can safely activate updates
- the edge-`ΔA_t` controller can be made behaviorally active without breaking graph validity

But it also shows:

- activation alone is not enough
- the currently reconstructed runtime-safe closed-loop objective still does not produce useful task outcomes
- offline `ΔA_t` quality has not yet transferred into a strong closed-loop controller

### Should ΔA_t become a main result?

No.

At this point, `ΔA_t` should remain future work.

The honest conclusion is:

- offline runtime-safe `ΔA_t` learning is promising
- conservative runtime projection can be made active and safe
- but closed-loop task benefit remains unresolved

The next likely step, if pursued later, is better runtime calibration and decision structure, for example:

- preserve vs non-preserve gating first
- context-dependent `eta`
- tighter mapping from predicted edge deltas to benchmark-relevant graph health changes

Until that is validated, the engineered-feature topology MLP remains the paper headline system.

## Edge-to-node aggregated closed-loop controller

To test whether the main weakness was that independent edge updates were too local and scattered, I added an isolated edge-to-node aggregated runtime controller under:

- `results/runtime_safe_delta_a_closed_loop_edge_to_node_aggregated/`

This controller:

1. loads the existing calibrated edge-only weighted-CE `ΔA_t` model
2. predicts edge labels:
   - `decrease`
   - `preserve`
   - `increase`
3. filters low-confidence non-preserve edge predictions
4. aggregates the remaining edge intent by **source node**
5. converts that aggregate into node actions:
   - `dampen`
   - `amplify`
   - `preserve`
6. applies bounded node-weight updates with clipping, graph-health checks, and all-zero prevention

### Runtime audit

Saved audit:

- `results/runtime_safe_delta_a_closed_loop_edge_to_node_aggregated/runtime_input_audit.json`

Runtime status:

- runtime-safe graph reconstruction: `yes`
- node feature dimension: `30`
- edge feature dimension: `19`
- forbidden fields used: `none`
- optional global gate used: `false`

The optional local-global / global-risk gate was skipped in this pass. This run used only the calibrated runtime-safe edge model and did not add any extra outcome-driven gate.

### Closed-loop result

Compared with the earlier raw edge conservative wrapper, this controller was clearly more active:

#### Raw edge conservative controller

- final-answer accuracy: `0.000`
- raw non-preserve prediction fraction: `0.201`
- applied non-preserve update fraction: `0.000`
- average changed edges per step: `0.000`

#### Edge-to-node aggregated controller

- final-answer accuracy: `0.000`
- raw non-preserve prediction fraction: `0.202`
- filtered edge non-preserve rate: `0.051901`
- applied non-preserve update fraction: `0.014`
- average nodes changed per step: `0.282`
- mean absolute node delta: `0.013222`

So the aggregation logic did accomplish one useful thing:

- it turned an inert controller into an active but still safe controller

### Did it beat the baselines?

No.

In this isolated runtime-safe benchmark:

- `edge_to_node_delta_controller final_answer_accuracy = 0.000`
- `edge_delta_conservative_controller final_answer_accuracy = 0.000`
- `no_controller final_answer_accuracy = 0.000`
- `static_equal_weights final_answer_accuracy = 0.000`
- `rule_oracle_topology_controller final_answer_accuracy = 0.000`
- `learned_mlp_topology_controller final_answer_accuracy = 0.000`

So:

- it did **not** beat `no_controller` or `static_equal_weights`
- it did **not** beat the earlier raw edge `ΔA_t` controller on outcome accuracy
- it did **not** approach the validated engineered-feature MLP headline at `0.597`

### Failure-mode behavior

No failure mode improved on task outcome.

Examples:

- `citation_laundering`
  - applied non-preserve update fraction: `0.013`
  - average nodes changed per step: `0.250`
  - final-answer accuracy: `0.000`
- `false_consensus`
  - applied non-preserve update fraction: `0.013`
  - average nodes changed per step: `0.250`
  - final-answer accuracy: `0.000`
- `liveness_loop`
  - applied non-preserve update fraction: `0.024`
  - average nodes changed per step: `0.485`
  - final-answer accuracy: `0.000`
  - liveness failure rate: `1.000`

So:

- `citation_laundering`: no improvement
- `false_consensus`: no improvement
- `liveness_loop`: still unresolved

### Safety diagnostics

The controller remained safe:

- clipping occurred but stayed bounded
- normalization failures: `0`
- no invalid / NaN / all-zero weight incidents were observed

So the controller was not failing because it destabilized graph weights. It was failing because the activated local interventions still did not translate into better global behavior.

### Bottom line

The edge-to-node aggregated `ΔA_t` controller is a better **behavioral wrapper** than the inert raw edge conservative controller, but it is still not a competitive closed-loop controller.

Current interpretation:

- offline `ΔA_t` learning remains promising
- runtime-safe local aggregation is feasible
- but the offline-to-online transfer problem is still unresolved

So `ΔA_t` control should remain future work rather than a main result.
