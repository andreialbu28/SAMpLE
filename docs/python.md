# Python package (`sample_ml`)

The C++ library needs nothing from Python. `sample_ml` covers the parts of the
SAMpLE workflow that live outside the simulation:

| Module | Purpose | CLI |
|--------|---------|-----|
| `sample_ml.preprocessing` | raw CSV → cleaned, feature-engineered CSV; chronological split | `sample-ml preprocess`, `sample-ml split` |
| `sample_ml.training` | reference offline training (ARX, RF, XGBoost, LSTM) → ONNX artefact | `sample-ml train` |
| `sample_ml.artifact` | package **any** ONNX model as a deployment artefact | — |

```bash
pip install -e .            # preprocessing + artefacts
pip install -e ".[train]"   # + the reference training workflow (scikit-learn, XGBoost, PyTorch, ...)
```

`requirements.txt` pins the exact versions the case studies were validated with.

Every command takes a JSON config. Its `paths` entries are resolved against
the config file's directory, and keys starting with `_` are comments.

## Preprocessing

```bash
sample-ml preprocess --config configs/preprocessing.json   # → cleaned_data.csv, report, figure
sample-ml split      --config configs/preprocessing.json   # → train_stream.csv, test_set.csv
```

```python
from sample_ml.preprocessing import run, split
run("configs/preprocessing.json")
split("configs/preprocessing.json", train_fraction=0.8)
```

Load → clean (numeric coercion, NaN removal) → feature engineering (cyclical
`sin/cos` encodings of time-of-day, day-of-week, month and day-of-year, weekend
flag, total power) → statistics → 9-panel diagnostic figure → export. The split
never shuffles: `test_set.csv` always lies in the future of `train_stream.csv`.

Outputs in `paths.output_dir`: `cleaned_data.csv`, `normalization_params.csv`
(mean/std/min/max per column), `preprocessing_report.txt`, `data_analysis.png`,
and after `split` `train_stream.csv` / `test_set.csv`.

### Keys

| Key | Required | Meaning |
|-----|----------|---------|
| `dataset_name` | yes | label used in plot titles and the report |
| `paths.dataset` | yes | raw CSV (e.g. `data/tetuan_power_consumption.csv`) |
| `paths.output_dir` | yes | where outputs go |
| `loader.skip_rows` | yes | rows to skip at the top (1 skips the original header) |
| `loader.has_header` | yes | `false` → names come from `column_names` |
| `loader.column_names` | yes | one name per CSV column, in file order |
| `loader.timestamp_formats` | yes | `strptime` formats tried in order |
| `loader.timestamp_column` | no | column holding the time, renamed to `timestamp` (default `timestamp`) |
| `numeric_columns` | yes | columns coerced to numbers; unparsable cells become NaN and the row is dropped |
| `power_zones` | yes | columns summed into `total_power` and plotted per zone |
| `environmental_columns` | yes | columns correlated with the power zones in the analysis |
| `feature_engineering.cyclical_features` | yes | `{ "hour": {"period": 24}, … }` → `<name>_sin`, `<name>_cos` |
| `feature_engineering.weekend_threshold_dow` | yes | day-of-week from which `is_weekend` is 1 (5 = Saturday) |
| `visualization` | yes | `time_series_sample`, `figure_size`, `dpi`, `output_filename` |
| `outputs` | yes | `cleaned_data_filename`, `norm_params_filename`, `report_filename` |
| `insights.peak_analysis_zone` | yes | zone used for the peak/trough-hour analysis |
| `training_contract.required_columns` | no | columns that must exist in the cleaned CSV; a missing one aborts the run |
| `split.train_fraction` | no | fraction of rows in `train_stream.csv` (default 0.8) |


## Training

```bash
sample-ml train --config configs/training/xgb.json
```

```python
from sample_ml.training import train
metrics = train("configs/training/xgb.json")     # {'rmse': ..., 'mae': ..., 'r2': ...}
```

The training pipeline auto-detects the timestamp and the numeric feature
columns (minus `exclude_columns`), optionally adds lagged targets and sliding
windows, standardises features and target on the training split, and splits
train / validation / test **chronologically**. It trains the model, evaluates
it, exports ONNX and writes a complete deployment artefact into
`paths.output_dir`, including `sim_config.json`:

```bash
sample_sim --config <output_dir>/sim_config.json
```

| Model | `model.type` | ONNX input | Notes |
|-------|--------------|------------|-------|
| ARX | `arx` | `[batch, F]` | ridge regression on lagged targets + exogenous inputs |
| Random Forest | `rf` | `[batch, F]` | scikit-learn, exported with skl2onnx |
| XGBoost | `xgb` | `[batch, F]` | exported with onnxmltools; early stopping on the validation split |
| LSTM | `lstm` | `[batch, W, F]` | PyTorch (bi)LSTM; best weights exported; `test_set.csv` starts with `W − 1` warm-up rows so the simulator scores exactly the Python test windows |

Tabular models with `rf_flatten_window: true` receive the whole window as one
flat vector (`F = sequence_length × features`), which is why their artefacts
have hundreds of inputs.

### Skeleton

```json
{
  "paths": { "dataset": "../outputs/cleaned_data.csv", "output_dir": "../outputs/models/xgb" },
  "data":  { "target_column": "zone1_power", "exclude_columns": ["zone2_power", "zone3_power"],
             "lag_target_steps": [1, 2, 3, 6, 12, 36], "rf_flatten_window": true, "sequence_length": 12 },
  "model": { "type": "xgb", "n_estimators": 1000, "max_depth": 6, "learning_rate": 0.05 },
  "training": { "batch_size": 256 },
  "outputs": { "best_model_filename": "best_model.pt",
               "norm_features_mean": "norm_features_mean.txt", "norm_features_std": "norm_features_std.txt",
               "norm_target_params": "norm_target_params.txt", "training_log_filename": "training_log.csv",
               "report_filename": "training_report.txt", "loss_plot_filename": "loss_curve.png",
               "prediction_plot_filename": "predictions.png" }
}
```

Copy the `outputs` block from an example config; the names are shared by all models.

### `data`

| Key | Default | Meaning |
|-----|---------|---------|
| `target_column` | — (required) | column to predict |
| `feature_columns` | auto | explicit whitelist; disables auto-detection |
| `exclude_columns` | `[]` | removed from the auto-detected features (leaky or redundant columns) |
| `timestamp_column` | auto | column holding the time; auto-detected if absent |
| `auto_cyclical` | `[]` | `{accessor, period}` → `<accessor>_sin/_cos` from the timestamp (`accessor` is any pandas `.dt` attribute) |
| `add_is_weekend` | `false` | adds `is_weekend` |
| `lag_target_steps` | `[]` | adds `<target>_lag<k>` columns (the target's own past, i.e. the AR part of ARX) |
| `sequence_length` | 12 | window length |
| `rf_flatten_window` | `false` | tabular models see the whole window `[N, seq_len × F]` instead of the last step |
| `test_size`, `val_size` | 0.15, 0.15 | chronological split: train first, then validation, then test |
| `random_seed` | 42 | seeds Python, NumPy and PyTorch (weight init, mini-batch shuffling) |
| `sample_period_sec` | measured | tick period written to `sim_config.json`; measured from the timestamps when absent |

### `model`

`type` selects the model: `arx`, `rf`, `xgb` or `lstm`. The other keys are the
model's own hyper-parameters:

| `type` | Keys |
|--------|------|
| `arx` | `ar_order`, `alpha` (ridge), `fit_intercept`, `arx_exclude_cols` |
| `rf` | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`, `random_state`, `rf_exclude_cols` |
| `xgb` | `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `early_stopping_rounds`, `reg_alpha`, `reg_lambda`, `tree_method`, `random_state`, `xgb_exclude_cols` |
| `lstm` | `hidden_size`, `num_layers`, `dropout`, `bidirectional` |

### `training` (LSTM)

`epochs`, `batch_size`, `learning_rate`, `weight_decay`, `grad_clip_norm`,
`early_stopping_patience`, `warmup_epochs` and an `lr_scheduler` block
(`type`, `T_0`, `T_mult`, `eta_min`). Tabular models only read `batch_size`.

### Differences between model configs

| Key | arx / rf / xgb | lstm |
|-----|----------------|------|
| `lag_target_steps` | set | absent |
| `rf_flatten_window` | `true` for rf and xgb | absent |
| `sequence_length` | 12 | 36 (Tetuan) / 12 (UCI) |

The LSTM config omits the lag features so its `n_features` stays stable across
re-runs.

### Adding a model

```python
from sample_ml.training import register_model, train
from sample_ml.training.base_model import BaseModel

class MyModel(BaseModel):
    @classmethod
    def from_config(cls, config, n_features): ...
    def fit(self, X_train, y_train, X_val, y_val): ...   # returns a history dict
    def predict(self, X): ...
    def save(self, path): ...
    def load(self, path): ...
    def summary(self): ...
    def export_onnx(self, n_features_actual): ...       # optional: writes <output_dir>/my_model.onnx

register_model("my", MyModel)                           # pytorch=True for nn.Module models
train("configs/training/my.json")                       # "model": {"type": "my", ...}
```

## Artefacts for externally trained models

See [ONNX backend → Packaging any model](backends/onnx.md#packaging-any-model):
`sample_ml.write_artifact(out_dir, onnx_model, feature_names, ...)`.
