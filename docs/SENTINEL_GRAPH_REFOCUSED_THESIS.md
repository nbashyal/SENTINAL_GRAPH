# SENTINEL-GRAPH Refocused Thesis

## Core Claim

SENTINEL-GRAPH is a learned sidecar controller for **influence topology** in multi-agent LLM systems.

It does not attempt to replace the agents, own the entire reasoning process, or guarantee truth directly. Instead, it observes the communication and influence graph and applies small, interpretable topology interventions such as:

- preserving a healthy influence pattern
- amplifying productive agents
- damping harmful agents
- rebalancing domination before it becomes unstable

## Why The Project Narrowed

Earlier phases established useful infrastructure but broadened the control problem too far.

- V1 built the simulator, graph schemas, oracle logic, and data pipeline.
- V2 and V2.1 built offline learned-controller baselines and stronger evaluation splits.
- V3 showed that learned controllers do change closed-loop behavior, but also showed that final-answer accuracy alone is too coarse.
- V4 tried a richer structured diagnosis and action-package formulation, but that first structured pass was too ambitious.

The lesson was clear:

**Broad intervention semantics were harder to learn and harder to validate than the narrower graph-topology problem.**

## Why Topology Control Fits The Research Program

The repository already models an agent communication graph with weighted influence edges. That makes topology control a natural graph-control problem:

- harmful branches can dominate if influence is left unchecked
- useful critics or evidence-grounded agents can become underweighted
- graph health depends on maintaining enough connectivity without letting one bad branch take over

This is exactly the kind of sidecar-control problem that should be testable without claiming to solve all of multi-agent reasoning.

## Current Supported Thesis

The strongest supported claim after V5.1 is:

**A learned influence-topology sidecar can outperform non-intervening baselines, and can slightly outperform a conservative heuristic topology oracle, even after train/runtime alignment removes the earlier feature-path mismatch.**

What is supported:

- learned topology control is measurable
- the learned MLP controller improves downstream behavior over `no_controller` and `static_equal_weights`
- `dampen_harmful` is the most important beneficial learned behavior

What is not supported yet:

- topology-only control solving `liveness_loop`
- topology-only control replacing routing or stopping semantics
- graph-native models being necessary yet

## Why PyG, RL, And Spectral Regularization Are Deferred

Those are valid future directions, but they are not the current bottleneck.

The current bottlenecks are:

- action semantics
- loop-specific supervision
- topology-role labeling
- online robustness under loop pressure

So the project deliberately defers:

- PyTorch Geometric
- reinforcement learning
- spectral regularization

until the narrower topology-control thesis is as clean as possible.

## What Counts As Progress Now

Near-term progress should improve one or more of:

- harmful-agent damping quality
- closed-loop stability under `liveness_loop`
- topology-health metrics such as entropy, domination, fragmentation, and spectral connectivity
- consistency between offline supervision and runtime deployment

That is the lens through which the current repository is organized.
