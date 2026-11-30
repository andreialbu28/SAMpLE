# Configuration

One JSON file configures a model and its simulation. It has five sections, and
every key is optional (framework defaults apply). Relative paths are resolved
against the **directory of the config file**, so a config and the files it
references can be moved together. `//` line comments are accepted.

```json
{
  "model": {
    "backend": "online",
    "type": "hedge",
    "params": { "eta": 0.8 }
  },
  "dataset": {
    "csv_path": "data/test_set.csv",
    "target_col": "zone1_power",
    "feature_names": ["temp_outdoor", "humidity", "hour_sin", "hour_cos"],
    "train_csv": "data/train_stream.csv"
  },
  "simulation": {
    "period_sec": 600,
    "max_samples": -1,
    "output_csv": "results/hedge.csv",
    "forecast": { "horizon_steps": 1008, "mode": "seasonal_replay" }
  },
  "validation": { "error_threshold": 2000, "target_min": 0, "target_max": 60000 },
  "debug": { "every_n_samples": 1000, "verbose": false }
}
```

## `model`

| Key | Default | Meaning |
|-----|---------|---------|
| `backend` | `"online"` | `"online"`, `"onnx"`, or any name added to `BackendRegistry` |
| `type` | `"ewrls_arx"` (online) | online learner ([list](backends/online.md)); for ONNX only a label |
| `params` | `{}` | learner hyper-parameters; unknown keys are ignored |
| `artifacts_dir` | `.` | ONNX: artefact directory ([format](backends/onnx.md)) |
| `onnx_path` | the only `*.onnx` in `artifacts_dir` | ONNX graph |
| `norm_mean_path`, `norm_std_path`, `norm_target_path` | `<artifacts_dir>/norm_*.txt` | normalisation files |
| `window_size` | from the ONNX input shape | only for graphs with a dynamic sequence length |
| `num_threads` | 1 | ONNX Runtime intra-op threads |

## `dataset`

| Key | Meaning |
|-----|---------|
| `csv_path` | stream replayed by `CsvSource` / `Testbench` |
| `target_col` | ground-truth column |
| `feature_names` | input columns, in the order the model expects |
| `feature_names_file` | the same, one name per line (wins over `feature_names`) |
| `train_csv` | optional: an online learner is first trained on these rows in `initialize()` (no metrics) |

## `simulation`

| Key | Default | Meaning |
|-----|---------|---------|
| `period_sec` | 0 | TDF timestep. 0 = inherit from the cluster (`CsvSource` requires > 0) |
| `max_samples` | -1 | read at most N rows (-1 = all) |
| `output_csv` | none | per-tick results written by `CsvLogger` |
| `forecast.horizon_steps` | 0 | ticks without ground truth after the dataset ends |
| `forecast.mode` | `"seasonal_replay"` | cycle over the inputs of the last `replay_lag` rows, or `"hold_last"` (repeat the last row) |
| `forecast.replay_lag` | one week | in ticks |

## `validation`

Acceptance criteria. They drive the `valid` port and warnings; they never stop
the simulation.

| Key | Default | Meaning |
|-----|---------|---------|
| `error_threshold` | 0 (off) | maximum \|prediction − ground truth\| |
| `target_min`, `target_max` | ±∞ | plausible range of the prediction |

## `debug`

| Key | Default | Meaning |
|-----|---------|---------|
| `every_n_samples` | 0 (off) | print running metrics every N scored samples |
| `verbose` | false | print every tick |

## Output CSV

`CsvLogger` writes `t_sec, tick, predicted, actual_<target>, abs_error, status`
with `status` ∈ `warmup` (not ready), `ok`, `rejected` (outside `validation`),
`forecast` (no ground truth).

## Generated configs

`sample_ml` writes a ready-to-run config next to every trained model
(`<artefact>/sim_config.json`, backend `onnx`, paths relative to the artefact).
