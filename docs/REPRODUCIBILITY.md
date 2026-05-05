# Reproducibility

This document mirrors the public README, but with more explicit commands,
artifact paths, and smoke-test guidance.

The active public path is the **aligned topology controller** path. Internally,
it corresponds to the validated V5.1 topology-aligned checkpoint.

## Environment

Recommended install:

```bash
python3 -m pip install -e ".[dev,modeling]"
```

Core test command used throughout this repository:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

## Main Reproduction Path

### 1. Build aligned topology rows

Validated command:

```bash
python3 scripts/build_v5_1_topology_rows.py \
  --output data/training_rows_real_v5_1_topology_aligned.jsonl
```

Public wrapper alias:

```bash
python3 scripts/build_topology_rows.py
```

Expected outputs:

- validated:
  `data/training_rows_real_v5_1_topology_aligned.jsonl`
- public alias:
  `data/topology_rows_aligned.jsonl`

### 2. Train the topology MLP

Validated command:

```bash
python3 scripts/train_v5_topology_mlp.py \
  --input data/training_rows_real_v5_1_topology_aligned.jsonl \
  --class-weighted-loss \
  --output-dir results/topology_mlp
```

Public wrapper alias:

```bash
python3 scripts/train_topology_mlp.py --class-weighted-loss
```

Expected output directory:

- `results/topology_mlp/`

Typical files:

- `model.pt`
- `feature_keys.json`
- `label_maps.json`
- `scaler_stats.json`
- `metrics.json`
- confusion-matrix CSV artifacts

### 3. Train the topology GRU

Validated command:

```bash
python3 scripts/train_v5_topology_sequence_gru.py \
  --input data/training_rows_real_v5_1_topology_aligned.jsonl \
  --class-weighted-loss \
  --output-dir results/topology_gru
```

Public wrapper alias:

```bash
python3 scripts/train_topology_gru.py --class-weighted-loss
```

Expected output directory:

- `results/topology_gru/`

### 4. Run the closed-loop benchmark

Validated command:

```bash
python3 scripts/run_v5_topology_closed_loop.py \
  --output-dir results/topology_closed_loop \
  --include-v5-1-models
```

Public wrapper alias:

```bash
python3 scripts/run_topology_benchmark.py
```

Expected output directory:

- `results/topology_closed_loop/`

Expected artifacts include:

- `aggregate_metrics.csv`
- `aggregate_metrics.json`
- `controller_comparison.csv`
- `by_failure_mode_metrics.csv`
- `action_distribution.csv`
- `per_episode_traces.jsonl`

Expected validated headline, approximately:

- learned MLP topology controller around `0.597` final-answer accuracy
- rule-oracle topology controller around `0.580`
- `no_controller` around `0.333`
- `static_equal_weights` around `0.333`

Exact values can vary slightly with seeds and environment details.

## Smoke-Test Commands

These are the commands used to verify that the retained public path still runs
end to end.

### Full test suite

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

### Row-builder smoke check

```bash
python3 scripts/build_v5_1_topology_rows.py \
  --output /private/tmp/topology_rows_smoke.jsonl
```

### MLP smoke training

```bash
python3 scripts/train_v5_topology_mlp.py \
  --epochs 1 \
  --batch-size 64 \
  --class-weighted-loss \
  --output-dir /private/tmp/topology_mlp_smoke
```

### GRU smoke training

```bash
python3 scripts/train_v5_topology_sequence_gru.py \
  --epochs 1 \
  --batch-size 32 \
  --class-weighted-loss \
  --output-dir /private/tmp/topology_gru_smoke
```

### Closed-loop smoke run

```bash
python3 scripts/run_v5_topology_closed_loop.py \
  --output-dir /private/tmp/topology_closed_loop_smoke \
  --max-episodes-per-dataset 1 \
  --failure-modes clean false_consensus \
  --include-v5-baseline-mlp \
  --include-v5-1-models
```

Expected smoke outputs:

- `/private/tmp/topology_rows_smoke.jsonl`
- `/private/tmp/topology_mlp_smoke/`
- `/private/tmp/topology_gru_smoke/`
- `/private/tmp/topology_closed_loop_smoke/`

## Output Path Notes

Validated internal paths remain:

- `data/training_rows_real_v5_1_topology_aligned.jsonl`
- `results/v5_1_topology_offline/`
- `results/v5_1_topology_closed_loop/`

Public-facing wrapper defaults are intentionally friendlier:

- `data/topology_rows_aligned.jsonl`
- `results/topology_mlp/`
- `results/topology_gru/`
- `results/topology_closed_loop/`

The wrappers do not replace or delete the validated internal artifacts.

## Environment Note

In this environment, `torch` emits a local NumPy compatibility warning during
training and closed-loop smoke runs. The warning is noisy, but the tests,
training smoke runs, and closed-loop smoke benchmark still complete
successfully.

That warning is an environment issue, not a known correctness failure in the
topology-control code path.
