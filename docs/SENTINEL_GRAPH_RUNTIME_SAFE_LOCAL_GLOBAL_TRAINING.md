# SENTINEL-GRAPH Runtime-Safe Local-Global Training

## Why this pass exists

The runtime-safe `ΔA_t` work showed a consistent mismatch:

- local edge `ΔA_t` prediction looked promising offline
- but conservative closed-loop edge updates did not improve task outcomes

The likely reason is structural:

- edge and node updates are local
- task success is global

This pass tests a simple offline multi-head graph model that learns both:

- local influence updates
- global topology / outcome signals

It does **not** modify the validated engineered-feature MLP path and does **not** run closed loop.

## Files

Implemented:

- [sentinel_graph/runtime_safe_local_global_model.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/runtime_safe_local_global_model.py)
- [scripts/train_runtime_safe_local_global_model.py](/Users/nirmalbashyal/SENTINEL-GRAPH/scripts/train_runtime_safe_local_global_model.py)
- [tests/test_runtime_safe_local_global_model.py](/Users/nirmalbashyal/SENTINEL-GRAPH/tests/test_runtime_safe_local_global_model.py)

Outputs:

- `results/runtime_safe_local_global_control_training/`

## Dataset

Training used:

- `data/runtime_safe_graphs_local_global_control.jsonl`

The dataset provides:

- runtime-safe graph inputs only
- local labels:
  - edge delta
  - node delta
  - graph-level topology action
- global labels where available:
  - validated `final_answer_correct`
  - validated `liveness_failure`
  - validated `control_utility_score`
  - weaker row-level outcome metadata when validated labels are missing

Important label availability:

- success labels available: `3689`
  - validated closed-loop: `2543`
  - weaker row summary: `1146`
- liveness labels available: `3689`
  - validated closed-loop: `2543`
  - weaker row summary: `1146`
- utility labels available: `3043`
  - validated closed-loop: `2543`
  - weaker row score: `500`

So the global outcome heads are partially supervised, not full-coverage.

## Architecture

Model:

- `RuntimeSafeLocalGlobalGAT`

Shared encoder:

- pure-PyTorch edge-aware GAT
- 2 layers
- hidden dim: `128`
- heads: `4`
- edge features used in attention score
- edge features also injected into message values
- residual connections
- LayerNorm
- ReLU
- dropout `0.1`

Heads:

1. edge update head
   - `decrease / preserve / increase`
2. node update head
   - `dampen / preserve / amplify / quarantine`
3. graph topology-action head
   - `preserve / amplify_productive / dampen_harmful / rebalance / quarantine_outlier`
4. global outcome heads
   - binary success head
   - binary liveness head
   - utility regression head

Graph pooling:

- mean pool
- max pool
- concatenated into the graph representation

## Loss

The `local_global` run optimized:

`L = lambda_edge * L_edge + lambda_node * L_node + lambda_graph * L_graph + lambda_success * L_success + lambda_liveness * L_liveness + lambda_utility * L_utility`

Used weights:

- `lambda_edge = 1.0`
- `lambda_node = 0.25`
- `lambda_graph = 0.5`
- `lambda_success = 0.25`
- `lambda_liveness = 0.25`
- `lambda_utility = 0.1`

Training setup:

- task: `local_global`
- class-weighted CE: `on`
- focal loss: `off`
- balanced sampler: `off`
- weight decay: `1e-4`
- dropout: `0.1`
- epochs requested: `30`
- best epoch: `25`
- best validation score: `0.9754`
- trajectory-aware split: `yes`

## Results

### Edge head

Test metrics:

- accuracy: `0.982`
- macro-F1: `0.961`
- weighted-F1: `0.983`
- preserve recall: `0.979`
- non-preserve recall: `0.999`
- non-preserve precision: `0.904`
- decrease recall: `0.998`
- increase recall: `0.998`

Comparison to prior edge-only weighted CE:

- prior edge-only: `0.757 / 0.587 / 0.789`
- local-global: `0.982 / 0.961 / 0.983`

### Node head

Test metrics:

- accuracy: `0.981`
- macro-F1: `0.947`
- weighted-F1: `0.982`
- preserve recall: `0.979`
- non-preserve recall: `0.999`
- dampen recall: `0.992`
- amplify recall: `0.997`
- quarantine recall: `1.000`

Comparison to prior node-only weighted CE:

- prior node-only: `0.647 / 0.475 / 0.722`
- local-global: `0.981 / 0.947 / 0.982`

### Graph action head

Test metrics:

- accuracy: `0.969`
- macro-F1: `0.946`
- weighted-F1: `0.969`

Comparison to engineered-feature MLP offline graph-action baseline:

- engineered-feature MLP offline: `0.636 / 0.533 / 0.606`
- local-global graph head: `0.969 / 0.946 / 0.969`

### Outcome heads

Test metrics:

Final answer correctness:

- accuracy: `0.998`
- F1: `0.999`
- support: `582`

Liveness failure:

- accuracy: `1.000`
- F1: `1.000`
- support: `582`

Control utility:

- MAE: `0.065`
- RMSE: `0.091`
- count: `477`

## Diagnostics

### Does adding graph-action and outcome heads improve edge delta prediction?

Yes, strongly offline.

Compared with the prior edge-only weighted CE baseline:

- edge macro-F1 rose from `0.587` to `0.961`
- preserve recall improved from `0.772` to `0.979`
- non-preserve precision improved from `0.410` to `0.904`

So the local-global setup appears much better calibrated than the earlier edge-only model.

### Does local-global training improve node update prediction?

Yes, strongly offline.

The node head substantially outperformed the earlier node-only weighted CE run on every reported metric.

### Does global outcome supervision improve non-preserve precision?

The offline evidence is consistent with that interpretation.

The biggest practical change is not just higher recall, but much better preserve / non-preserve balance:

- preserve recall stayed high
- non-preserve precision became much higher

That is exactly the kind of calibration the earlier edge-only model was missing.

### Does it reduce over-intervention risk?

Offline, yes.

The strongest evidence is the edge head:

- prior edge-only preserve recall: `0.772`
- local-global preserve recall: `0.979`

That suggests the model is no longer simply over-firing non-preserve actions.

### Do outcome heads learn anything meaningful?

Yes, at least offline.

They achieve near-perfect accuracy on the available labels, but this result needs caution:

- the supervision is partial
- some of the weaker outcome labels come from row-level metadata
- the simulator remains highly structured

So this is evidence of learnability, not yet evidence of robust causal value.

### Are validated closed-loop outcome labels too sparse?

They are sparse, but not unusably sparse.

Counts:

- validated global labels attached to `2543` records
- test split with available success/liveness labels: `582`

That is enough for an offline probe, but it is still far from full-coverage global supervision.

### Should this be considered for future closed-loop ΔA control?

Yes, as a future candidate.

This is the first offline result in the runtime-safe graph-native path that looks genuinely strong across:

- edge updates
- node updates
- graph action prediction
- global outcome prediction

But it is still **offline only**.

## Hierarchical Closed Loop

Implemented:

- [sentinel_graph/runtime_safe_local_global_closed_loop.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/runtime_safe_local_global_closed_loop.py)
- [scripts/run_runtime_safe_local_global_closed_loop.py](/Users/nirmalbashyal/SENTINEL-GRAPH/scripts/run_runtime_safe_local_global_closed_loop.py)
- [tests/test_runtime_safe_local_global_closed_loop.py](/Users/nirmalbashyal/SENTINEL-GRAPH/tests/test_runtime_safe_local_global_closed_loop.py)

Outputs:

- [results/runtime_safe_local_global_closed_loop_hierarchical](/Users/nirmalbashyal/SENTINEL-GRAPH/results/runtime_safe_local_global_closed_loop_hierarchical)

The runtime wrapper uses all available heads:

1. global gate:
   - graph-action confidence
   - predicted success probability
   - predicted liveness-risk probability
2. graph-action mode:
   - constrain which node actions are allowed
3. node head:
   - propose dampen / amplify / quarantine candidates
4. edge head:
   - require adjacent-edge support before applying a node edit
5. bounded projection:
   - clipped node updates
   - all-zero prevention
   - normalization-failure checks

Runtime audit:

- passed
- no forbidden runtime fields were used
- checkpoint feature names matched the trained local-global model

Closed-loop comparison:

- `hierarchical_local_global_controller = 0.333`
- `edge_to_node_delta_controller = 0.333`
- `no_controller = 0.167`
- `static_equal_weights = 0.333`
- `rule_oracle_topology_controller = 0.580`
- `learned_mlp_topology_controller = 0.570`

So the hierarchical controller:

- beats the weaker runtime-safe `no_controller`
- matches `static_equal_weights`
- does **not** beat the prior edge-to-node delta controller
- does **not** approach the validated engineered-feature MLP headline

By failure mode:

- `clean = 1.0`
- `memory_poisoning = 1.0`
- `citation_laundering = 0.0`
- `contamination_overclaim = 0.0`
- `false_consensus = 0.0`
- `liveness_loop = 0.0`

This means the controller is still not helping on the harder harmful-branch failures.

Gate and safety diagnostics:

- global gate allowed intervention on `920 / 1150` scored checkpoints
- global gate blocked `230 / 1150`
- gate reasons:
  - `graph_action_confidence`: `717`
  - `liveness_risk`: `203`
  - blocked: `230`
- average filtered non-preserve edge rate: `0.105`
- applied node non-preserve update rate: `0.109`
- average nodes changed per step: `0.547`
- edge-support block rate: effectively `0`
- normalization failures: `0`
- invalid / NaN / all-zero incidents: `0`

Interpretation:

- the controller is active and stable
- global gating does prevent some interventions, but not enough to improve outcomes
- edge support reduces arbitrary scattered edits, but not enough to help the benchmark
- `citation_laundering` and `false_consensus` do not improve
- `liveness_loop` remains unresolved

So this remains an **offline-to-online gap** result, not a new headline controller.

## Interpretation

This result is promising, but it should be interpreted carefully.

What it supports:

- local-global multi-head supervision is feasible
- adding graph-action and outcome supervision can dramatically improve offline local update prediction
- the representation is more aligned with system-level signals than edge-only `ΔA_t` training

What it does **not** support yet:

- any closed-loop improvement claim
- replacing the validated engineered-feature MLP headline
- claiming that graph-native local-global control already works online

The likely reason the numbers are so strong is that this dataset is still structurally coupled:

- local labels
- graph actions
- and many global labels

all come from the same simulation / replay process.

So the right interpretation is:

- this is a strong offline representation result
- it justifies a careful future closed-loop test
- it does not yet overturn the validated MLP headline

## Bottom line

The local-global model is the strongest offline graph-native result so far.

It substantially improves over:

- edge-only `ΔA_t`
- node-only `ΔA_t`
- offline graph-action baselines

and it appears to learn a much better preserve / non-preserve calibration.

That makes it a credible candidate for a later isolated closed-loop test, but only after careful runtime-safe integration.

For now, the validated paper headline remains:

- engineered-feature MLP topology controller
- closed-loop final-answer accuracy: `0.597`
