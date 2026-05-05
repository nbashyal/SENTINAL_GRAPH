# SENTINEL-GRAPH Classical Topology Baseline

## Purpose

This document reports a simple deterministic graph-control baseline for the topology-control paper comparison.

The baseline is intentionally classical and interpretable. It uses runtime-available topology features only and applies a small rule policy over the existing topology actions:

- `preserve`
- `amplify_productive`
- `dampen_harmful`
- `rebalance`
- `quarantine_outlier`

It does **not** use:

- oracle topology labels
- gold answers
- final outcomes
- control utility
- future timesteps
- controller identity

## Controller Logic

The baseline follows simple graph-control intuition:

- if harmful influence is high, damp or quarantine the harmful branch
- else if productive influence is too low, amplify productive agents
- else if domination or low entropy is detected, rebalance
- else preserve

Thresholds are configurable in the CLI and saved in the benchmark config.

## Benchmark Setup

Saved under:

- `results/v5_classical_topology_baseline/`

Coverage:

- datasets: `scifact`, `pubmedqa`
- failure modes:
  - `clean`
  - `contamination_overclaim`
  - `citation_laundering`
  - `memory_poisoning`
  - `liveness_loop`
  - `false_consensus`
- `25` episodes per dataset per failure mode
- `300` matched rollouts per controller

Compared controllers:

- `no_controller`
- `static_equal_weights`
- `rule_oracle_topology_controller`
- `classical_topology_controller`
- `learned_mlp_topology_controller`
- `learned_gru_topology_controller`

## Aggregate Results

| Controller | Final Accuracy | Macro-F1 | Weighted-F1 | Avg Messages | Control Utility |
|---|---:|---:|---:|---:|---:|
| `no_controller` | 0.333 | 0.333 | 0.500 | 0.000 | 0.172 |
| `static_equal_weights` | 0.333 | 0.333 | 0.500 | 7.667 | -0.124 |
| `classical_topology_controller` | 0.333 | 0.333 | 0.500 | 2.167 | -0.017 |
| `rule_oracle_topology_controller` | 0.580 | 0.398 | 0.672 | 3.207 | 0.362 |
| `learned_mlp_topology_controller` | 0.597 | 0.476 | 0.740 | 3.913 | 0.249 |
| `learned_gru_topology_controller` | 0.477 | 0.427 | 0.645 | 4.703 | -0.306 |

## Direct Answers

### Does the classical controller beat `no_controller` or `static_equal_weights`?

Only partially.

- It does **not** beat `no_controller` on final-answer accuracy.
- It ties `no_controller` at `0.333`.
- It does beat `static_equal_weights` on message cost and control utility, but not on final-answer accuracy.

So the classical controller is more reasonable than naive static rebalancing, but it is not a strong answer metric baseline.

### Does the learned MLP beat the classical controller?

Yes, clearly.

- learned MLP: `0.597`
- classical controller: `0.333`

The learned MLP is also much closer to the topology oracle:

- topology oracle: `0.580`

### Which failure modes does the classical controller help?

The classical controller helps mainly on:

- `clean`: `1.0`
- `memory_poisoning`: `1.0`

It does not help on:

- `citation_laundering`: `0.0`
- `contamination_overclaim`: `0.0`
- `false_consensus`: `0.0`
- `liveness_loop`: `0.0`

So the classical rules seem too brittle for the adversarial or consensus-skewed settings.

### Does the classical controller overuse `dampen_harmful` or `rebalance`?

It overuses a very small action palette:

- `amplify_productive`: `300`
- `dampen_harmful`: `350`
- `preserve`: `500`

It never uses:

- `rebalance`
- `quarantine_outlier`

So the problem is not excessive rebalancing. The problem is that the policy is too coarse and too reluctant to explore richer intervention structure.

### Does `liveness_loop` remain unresolved?

Yes.

For `liveness_loop`:

- classical controller final-answer accuracy: `0.0`
- classical controller liveness failure rate: `1.0`

That matches the broader topology-only finding:

- influence modulation alone still does not resolve loop failure

### What does this show about learning versus hand-designed graph rules?

This baseline is useful because it is transparent and graph-intuitive, but it also shows the value of learning.

What it shows:

- a simple hand-designed topology controller can encode the right **kind** of intuition
- but those intuitions are too brittle when applied with fixed thresholds and a tiny rule set
- the learned MLP is materially better at converting graph-state cues into useful interventions

So the paper can now compare against:

- naive non-intervening baselines
- a simple classical graph-control baseline
- a learned topology controller

That makes the learning claim stronger and more course-aligned.

## Bottom Line

The classical topology controller is a worthwhile comparison baseline, but it does not challenge the learned MLP result.

The most honest reading is:

- classical graph-control intuition alone is not enough
- learned topology control remains the strongest topology-only controller in the repository
- `liveness_loop` still requires something beyond topology modulation alone
