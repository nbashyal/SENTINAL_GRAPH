# SENTINEL-GRAPH Hierarchical Outcome-Aware Controller

## Overview

This document records an isolated runtime-safe experiment for a hierarchical outcome-aware topology controller. It does **not** replace the validated engineered-feature MLP topology controller, which remains the headline system result at **0.597 closed-loop final-answer accuracy**.

The motivation for this controller was the observed offline-to-online gap in prior runtime-safe `ΔA_t` and local-global graph-native experiments:

- edge-only `ΔA_t` prediction was feasible offline
- raw edge `ΔA_t` closed loop was safe but mostly inert
- edge-to-node aggregation was active and safe but still not outcome-improving
- local-global offline supervision was very strong, but closed-loop transfer remained weak

The core hypothesis here was that local edge/node predictions need an explicit global intervention layer at runtime.

## Architecture

The controller uses a pure-PyTorch edge-aware GAT encoder over the runtime-safe graph state:

- 2 edge-aware attention layers
- hidden dimension `128`
- `4` attention heads
- residual connections
- `LayerNorm`
- `ReLU`
- dropout

Heads:

- `intervention_gate`
  - binary `preserve / intervene`
- `graph_action_head`
  - `preserve / amplify_productive / dampen_harmful / rebalance / quarantine_outlier`
- `node_action_head`
  - `preserve / dampen / amplify / quarantine`
- `edge_support_head`
  - `preserve / decrease / increase`
- outcome heads
  - final-answer success
  - liveness failure
  - control utility

Runtime wrapper:

1. Build runtime-safe graph from current decision-time state.
2. Run all heads.
3. Apply a global intervention gate.
4. Constrain allowed node actions by graph-action mode.
5. Require local edge support before non-preserve node updates.
6. Apply bounded node-weight projection with clipping, normalization, and all-zero prevention.

## Offline Training Result

Training artifacts are under:

- `results/hierarchical_outcome_aware_controller/offline/`

Headline offline test metrics:

- gate head: `0.994` accuracy, `0.996` F1
- edge head: `0.984` accuracy, `0.962` macro-F1, `0.984` weighted-F1
- node head: `0.985` accuracy, `0.957` macro-F1, `0.985` weighted-F1
- graph-action head: `0.974` accuracy, `0.950` macro-F1, `0.974` weighted-F1
- success head: `0.998` accuracy, `0.999` F1
- liveness head: `1.000` accuracy, `1.000` F1
- utility head: `0.044` MAE, `0.085` RMSE

These numbers are very strong offline, but they should be interpreted alongside the earlier strict-split audit: the runtime-safe local-global regime remains vulnerable to shortcut-heavy weight-history structure even when direct forbidden-label leakage is not present.

## Closed-Loop Result

Closed-loop artifacts are under:

- `results/hierarchical_outcome_aware_controller/closed_loop/`

Aggregate final-answer accuracy:

- `rule_oracle_topology_controller = 0.580`
- `learned_mlp_topology_controller = 0.570`
- `static_equal_weights = 0.333`
- `edge_to_node_delta_controller = 0.333`
- `hierarchical_outcome_controller = 0.333`
- `no_controller = 0.167`

Other hierarchical closed-loop diagnostics:

- average messages: `1.987`
- average nodes changed per step: `0.524`
- raw non-preserve prediction rate: `0.114`
- applied non-preserve update rate: `0.105`
- mean absolute node delta: `0.026222`
- clipping rate: `0.185217`
- normalization failures: `0`
- invalid / NaN / all-zero incidents: `0`

By failure mode, the hierarchical controller only succeeded on:

- `clean = 1.0`
- `memory_poisoning = 1.0`

It remained at `0.0` on:

- `citation_laundering`
- `contamination_overclaim`
- `false_consensus`
- `liveness_loop`

## Interpretation

### Does it beat `no_controller` or `static_equal_weights`?

- It beats `no_controller` in this runtime-safe benchmark (`0.333` vs `0.167`).
- It does **not** beat `static_equal_weights` (`0.333` vs `0.333`).

### Does it approach or beat the validated MLP headline?

- No.
- The validated engineered-feature MLP remains clearly stronger at `0.597`.

### Does it beat the prior edge-to-node delta controller?

- No.
- It matches the prior edge-to-node delta controller at `0.333`.

### Does global gating prevent over-intervention?

- Yes, in the narrow safety sense.
- The controller remains stable and does not produce invalid weights.
- But the gate is not selective enough to convert offline signal into better task outcomes.

### Does edge support reduce scattered updates?

- Operationally, yes.
- The policy is structured and bounded rather than fully scattered.
- But that structural discipline still does not produce better closed-loop answers.

### Does it improve `citation_laundering` or `false_consensus`?

- No.
- Both remain at `0.0` in this run.

### Does `liveness_loop` remain unresolved?

- Yes.
- Topology-only runtime-safe control still does not solve `liveness_loop`.

## Conclusion

This controller should remain **exploratory future work**, not a candidate replacement for the validated headline system.

The main lesson is an offline-to-online gap:

- strong offline local/global supervision fit
- clean runtime-safe execution
- stable bounded intervention
- no meaningful task-level improvement over the simpler runtime-safe delta baselines

So the validated paper headline remains:

- engineered-feature MLP topology controller
- `0.597` closed-loop final-answer accuracy

The hierarchical outcome-aware controller is useful as evidence that adding more local/global graph-native heads is not, by itself, enough to guarantee stronger closed-loop influence control.
