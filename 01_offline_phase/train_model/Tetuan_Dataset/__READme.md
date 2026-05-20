# Power Consumption Forecasting Pipeline

A modular, dataset-agnostic machine learning pipeline for time-series regression.
Designed for easy comparison of multiple model architectures (LSTM, Random Forest, and future additions)
on any CSV dataset with a numeric target and an optional timestamp column.

Originally developed for the **Tetuan City Power Consumption** dataset as part of the
SystemC-AMS-ML power estimation research project at Politecnico di Torino (FDL2026).

---

## Project Structure

```
.
├── main.py                    # Entrypoint and dispatcher
├── base_model.py              # Abstract interface every model must implement
├── data_pipeline.py           # Dataset-agnostic data loading, feature engineering, normalisation
├── trainer.py                 # PyTorch training loop (LSTM path only)
├── evaluator.py               # Inference + metrics (model-agnostic)
├── visualizer.py              # Loss curves and prediction plots
├── exporter.py                # Saves normalisation params, logs, reports
├── model_lstm.py              # BiLSTM implementation
├── model_rf.py                # Random Forest implementation + ONNX export
├── config_lstm.json           # LSTM configuration
└── config_random_forest.json  # Random Forest configuration
```

---

## Quickstart

```bash
# Train the Random Forest
python main.py --config config_random_forest.json

# Train the LSTM
python main.py --config config_lstm.json
```

Outputs land in the directory specified by `paths.output_dir` in the config.

---

## Architecture Overview

### Design Philosophy

The pipeline was designed around one principle: **adding a new model should require
creating one new file and adding two lines to `main.py` — nothing else**.

This is enforced by:

1. A shared `BaseModel` abstract interface that every model implements
2. A single `DataPipeline` that produces the same data structures regardless of model type
3. Model-agnostic `Evaluator`, `Visualizer`, and `Exporter` stages
4. A `MODEL_REGISTRY` in `main.py` that routes execution based on `config["model"]["type"]`

### Execution Flow

```
main.py
  │
  ├── load_config()              Read JSON, identify model type
  ├── DataPipeline.build()       Produce loaders + flat arrays (Stage 1)
  │
  ├── [if pytorch]  _run_pytorch()
  │     ├── model.from_config()
  │     ├── Trainer.fit()        Full training loop with LR scheduling
  │     ├── Evaluator.evaluate() DataLoader-based inference
  │     ├── Visualizer           Loss curve + predictions
  │     └── TrainingExporter     Norm params + report
  │
  └── [if sklearn]  _run_sklearn()
        ├── model.from_config()
        ├── model.fit()          Direct fit on flat arrays
        ├── Evaluator.evaluate_flat()
        ├── model.export_onnx()  (if available)
        ├── Visualizer           Predictions only (no loss curve)
        └── TrainingExporter     Norm params + report
```

---

## Data Pipeline (`data_pipeline.py`)

The pipeline is fully dataset-agnostic. The only required config key is `target_column`.
Everything else is either auto-detected or has a default.

### Auto-detection

| Thing | Logic |
|---|---|
| Timestamp column | Checks for `datetime64` dtype → then name heuristics (`time`, `date`, `ts`, …) → then tries to parse every string column |
| Feature columns | All numeric columns except target, timestamp, and `exclude_columns` |

If `feature_columns` is explicitly set in the config, auto-detection is skipped entirely
and the whitelist is used as-is (backward compatible with older configs).

### Optional Enrichment (all opt-in)

**`auto_cyclical`** — generates sin/cos pairs from the timestamp column.
Always produces both components; no need to declare them separately.

```json
"auto_cyclical": [
  { "accessor": "hour",      "period": 24 },
  { "accessor": "dayofweek", "period": 7  },
  { "accessor": "month",     "period": 12 }
]
```
Produces: `hour_sin`, `hour_cos`, `dayofweek_sin`, `dayofweek_cos`, `month_sin`, `month_cos`.
The accessor is any valid `pandas.Series.dt` attribute.

**`add_is_weekend`** — adds `is_weekend = int(dayofweek >= 5)`.

**`lag_target_steps`** — inserts lagged copies of the target as extra features *before*
sequence windowing. E.g. `[1, 2, 3, 6, 12, 36]` adds `zone1_power_lag1` … `zone1_power_lag36`.
Rows where any lag is NaN (the first `max(steps)` rows) are dropped automatically.
**This is the single most impactful feature for RF/sklearn models** because it gives the
model direct access to recent values — the primary predictor in any autocorrelated time series.

**`rf_flatten_window`** — when `true`, the entire sequence window `[N, seq_len, F]` is
flattened to `[N, seq_len × F]` for the sklearn path, giving the model full temporal context
of all features across the window. The LSTM is unaffected (it always sees `[N, seq_len, F]`).

### Two Output Paths

After `build()`, the pipeline exposes two parallel data representations:

| Path | Shape | Used by |
|---|---|---|
| DataLoaders (`train_loader`, `val_loader`, `test_loader`) | `[batch, seq_len, n_features]` | LSTM and any future PyTorch model |
| Flat arrays (`X_train_flat`, etc.) | `[N, seq_len×F]` or `[N, F]` | RF and any future sklearn model |

Both paths share the same `Normalizer` (fit on training split only) and the same
chronological train/val/test split. This guarantees apples-to-apples model comparisons.

### Normalisation

`StandardScaler` is applied separately to features and target.
The scaler is **fit only on the training split** and applied to val/test — no data leakage.
Feature mean/std and target mean/std are saved as `.txt` files for use in C++ inference
(SystemC simulator).

---

## Base Model Interface (`base_model.py`)

Every model implements:

```python
class BaseModel(ABC):
    def predict(self, X: np.ndarray) -> np.ndarray  # [N,F] → [N]
    def fit(self, X_tr, y_tr, X_va, y_va) -> dict   # returns history dict
    def save(self, path: str)
    def load(self, path: str)
    def summary(self)
    def from_config(cls, config, n_features) -> BaseModel  # classmethod
```

The `history` dict returned by `fit()` must contain at minimum:
- `train_loss`: list of per-epoch training losses
- `val_loss`: list of per-epoch validation losses
- `lr_history`: list of learning rates per epoch
- `best_epoch`: int
- `best_val_loss`: float

This contract lets `Evaluator`, `Visualizer`, and `Exporter` work with any model
without knowing what type it is.

---

## Models

### LSTM (`model_lstm.py`)

A bidirectional LSTM with a two-layer fully connected head.

```
Input: [batch, seq_len, n_features]
  └─ BiLSTM (2 layers, hidden=64/direction, dropout=0.3 inter-layer)
       └─ Concatenate last hidden states of both directions → [batch, 128]
            └─ LayerNorm → Dropout(0.3) → Linear(128→32) → GELU → Linear(32→1)
Output: [batch, 1]
```

Training is handled by `Trainer` (not `model.fit()`) because the LSTM needs
DataLoaders, gradient clipping, and a cosine LR schedule with warmup —
complexity that doesn't belong inside the model class.
`LSTMPowerModel.fit()` raises `NotImplementedError` to make this explicit.

**Key training decisions:**
- `CosineAnnealingWarmRestarts` instead of `ReduceLROnPlateau`: the plateau scheduler
  was effectively inert (best epoch was epoch 2–3, early stopping fired at epoch 17–18,
  the LR only dropped once well after overfitting had already occurred)
- 5-epoch linear warmup to prevent the large first-step gradient from locking the model
  into a shallow minimum
- `batch_size=256` for smoother gradient estimates; `weight_decay=5e-4` as primary
  regularisation; `grad_clip=0.5` to reduce noisy early updates

**Note on `lag_target_steps` and LSTM:**
The LSTM config deliberately omits `lag_target_steps`. The recurrence mechanism already
captures temporal dependencies, and adding lag features would change `n_features`,
breaking compatibility with any saved checkpoint.

### Random Forest (`model_rf.py`)

Wraps `sklearn.ensemble.RandomForestRegressor` in the `BaseModel` interface.

**Key design decisions vs. the original standalone script:**
- Uses the same chronological split as the LSTM (not the stratified every-7th-row split
  the original used), making model comparisons valid
- `zone2_power` / `zone3_power` excluded via `rf_exclude_cols` to prevent data leakage
  (these are not available at inference time in the C++ simulator)
- ONNX export via `skl2onnx` for deployment in C++ ORT inference

**Why the baseline RF (R²=0.49) was so poor:**
The original config used `sequence_length=1`, meaning the RF saw only the current timestep.
With no temporal context, `hour_sin` dominated the importance at 52% — the model was
essentially just learning the average power by hour-of-day.

**Why the improved RF (R²=0.97) works:**
Three changes together:
1. `lag_target_steps` gives direct access to recent power values — the most predictive signal
2. `rf_flatten_window` with `sequence_length=12` gives full 2-hour context of all features
3. Deeper trees (`max_depth=15`) to capture interactions between lag features

The feature importance in the improved run confirms this: the top ~15 features are all
`zone1_power_lagN_lagM` terms, with meteorological features appearing only after those.

### XGBoost (`model_xgb.py`)

Gradient boosting regressor wrapping `xgboost.XGBRegressor` in the `BaseModel` interface.

**Why boosting over bagging (RF):**
RF builds many independent deep trees and averages them. XGBoost builds trees
*sequentially*, each correcting the residuals of the previous. On datasets with
strong autoregressive signals (lag features dominating), boosting captures the
residual structure more efficiently — typically lower RMSE with the same features.

```
Iteration 1: fit tree on (y_true)
Iteration 2: fit tree on residuals of iteration 1
Iteration 3: fit tree on residuals of iteration 2
...
Final prediction = sum of all tree outputs × learning_rate
```

**Key hyperparameter decisions:**

| Param | Value | Rationale |
|---|---|---|
| `n_estimators` | 1000 | Upper bound — native early stopping handles the actual count |
| `max_depth` | 6 | XGBoost canonical default; deep trees + boosting = overfitting |
| `learning_rate` | 0.05 | Slow LR + many trees generalises better than fast LR + few |
| `subsample` | 0.8 | Row subsampling — reduces variance like RF bootstrap |
| `colsample_bytree` | 0.8 | Feature subsampling per tree — like RF `max_features` |
| `min_child_weight` | 10 | Minimum sum of instance weight in a leaf — equivalent to `min_samples_leaf` |
| `early_stopping_rounds` | 50 | Stops when val RMSE doesn't improve for 50 consecutive rounds |

**Native early stopping:** unlike RF which always builds all trees, XGBoost's `fit()`
accepts `eval_set=[(X_val, y_val)]` directly. Training stops automatically at the
best validation iteration. The history dict records actual trees used vs. the maximum.

**ONNX export:** via `skl2onnx`, same pipeline as RF. Output: `xgb_model.onnx`.

---

## Configuration System

### Minimal Config (fully auto-detected)

```json
{
  "paths": { "dataset": "mydata.csv", "output_dir": "./output" },
  "data":  { "target_column": "my_target" },
  "model": { "type": "rf" }
}
```

The pipeline will auto-detect the timestamp column, all numeric features,
and apply all defaults (`sequence_length=12`, `test_size=0.15`, `val_size=0.15`).

### Full Config (all options explicit)

```json
{
  "paths": { "dataset": "mydata.csv", "output_dir": "./output" },
  "data": {
    "target_column":    "my_target",
    "timestamp_column": "ts",
    "feature_columns":  ["feat1", "feat2"],
    "exclude_columns":  ["leaky_col", "redundant_col"],
    "auto_cyclical": [
      { "accessor": "hour",  "period": 24 },
      { "accessor": "month", "period": 12 }
    ],
    "add_is_weekend":    true,
    "lag_target_steps":  [1, 2, 3, 6, 12],
    "rf_flatten_window": true,
    "sequence_length":   12,
    "test_size":         0.15,
    "val_size":          0.15
  },
  "model": {
    "type":          "rf",
    "n_estimators":  300,
    "max_depth":     15,
    "min_samples_leaf": 10,
    "max_features":  "sqrt",
    "rf_exclude_cols": []
  },
  "training": { "batch_size": 256 },
  "outputs": {
    "best_model_filename":      "best_model.pt",
    "norm_features_mean":       "norm_features_mean.txt",
    "norm_features_std":        "norm_features_std.txt",
    "norm_target_params":       "norm_target_params.txt",
    "training_log_filename":    "training_log.csv",
    "report_filename":          "training_report.txt",
    "loss_plot_filename":       "loss_curve.png",
    "prediction_plot_filename": "predictions.png"
  }
}
```

### Config Defaults

| Key | Default | Notes |
|---|---|---|
| `timestamp_column` | auto-detect | Override if detection fails |
| `feature_columns` | auto-detect (all numeric except target) | Set to whitelist |
| `exclude_columns` | `[]` | Applied only when auto-detecting |
| `auto_cyclical` | `[]` | No cyclical features |
| `add_is_weekend` | `false` | |
| `lag_target_steps` | `[]` | No lags |
| `rf_flatten_window` | `false` | Last timestep only |
| `sequence_length` | `12` | |
| `test_size` | `0.15` | |
| `val_size` | `0.15` | |
| `batch_size` | `256` | LSTM/PyTorch only |

---

## Adding a New Model

1. **Create `model_xxx.py`** implementing `BaseModel`. The `fit()` method must return
   a history dict with `train_loss`, `val_loss`, `lr_history`, `best_epoch`, `best_val_loss`.
   For sklearn models with no epochs, return single-element lists and set `lr_history=[0.0]`.

2. **Add to `MODEL_REGISTRY` in `main.py`**:
   ```python
   MODEL_REGISTRY = {
       "lstm": {"pytorch": True},
       "rf":   {"pytorch": False},
       "xgb":  {"pytorch": False},   # already added
   }
   ```

3. **Add a branch in `_build_model()` in `main.py`**:
   ```python
   if mtype == "xgb":
       from model_xgb import XGBPowerModel
       return XGBPowerModel.from_config(config, n_features)
   ```

4. **Optionally add a branch in `exporter.py`** `_model_section()` / `_training_section()`
   for a clean training report. If omitted, the generic fallback dumps all config keys.

5. **Create `config_xgb.json`** with `"model": { "type": "xgb", ... }`.

No other files need to change.

---

## Outputs

Each run produces the following in `output_dir`:

| File | Description |
|---|---|
| `best_model.pt` / `best_model.pkl` | Best checkpoint (lowest val loss) |
| `final_model.pt` | Weights at last epoch (LSTM only) |
| `rf_model.onnx` | ONNX graph for C++ ORT inference (RF only) |
| `norm_features_mean.txt` | Feature scaler means (for C++ inference) |
| `norm_features_std.txt` | Feature scaler stds |
| `norm_target_params.txt` | `[target_mean, target_std]` |
| `training_log.csv` | Per-epoch `train_loss`, `val_loss`, `lr` |
| `training_report.txt` | Human-readable summary of the full run |
| `loss_curve.png` | Train/val MSE + LR schedule (LSTM only) |
| `predictions.png` | Time series + scatter plot of predictions vs actual |

---

## Results on Tetuan Dataset

| Model | Config | R² | RMSE (W) | MAPE | Notes |
|---|---|---|---|---|---|
| RF baseline | `seq_len=1`, no lags | 0.49 | 4307 | 13.8% | Single timestep, no temporal context |
| RF improved | `seq_len=12`, lags `[1,2,3,6,12,36]` | **0.97** | **984** | **2.37%** | Lag features dominate importance |
| XGBoost | `seq_len=12`, lags `[1,2,3,6,12,36]` | TBD | TBD | TBD | Expected marginal gain over RF |
| BiLSTM | `seq_len=36`, bidirectional | TBD | TBD | TBD | |

The jump from R²=0.49 to R²=0.97 on the RF is entirely explained by adding
temporal context via lag features and window flattening. The dominant features
in the improved RF are all `zone1_power_lagN` terms — confirming that recent
power history is the primary predictor.

Notably, `day_of_week` and `is_weekend` contribute near-zero importance,
suggesting that in this dataset, temporal patterns are driven by hour-of-day
and meteorological conditions rather than day-of-week.

---

## Dependencies

```
torch
numpy
pandas
scikit-learn
matplotlib
skl2onnx        # RF → ONNX export
onnxruntime     # ONNX validation
```

Install:
```bash
pip install torch numpy pandas scikit-learn matplotlib skl2onnx onnxruntime
```