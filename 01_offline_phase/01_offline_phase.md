# Power Consumption Forecasting Pipeline

A modular, config-driven ML pipeline for time-series regression. Supports LSTM (BiLSTM), Random Forest, and XGBoost backends through a common `BaseModel` interface. All downstream components — evaluation, visualisation, export — are model-agnostic and operate through the shared contract.

---

## Table of Contents

1. [High-Level Architecture](#high-level-architecture)
2. [Directory Structure](#directory-structure)
3. [Component Reference](#component-reference)
   - [DataPipeline](#datapipeline)
   - [BaseModel](#basemodel)
   - [LSTMPowerModel](#lstmpowermodel)
   - [RFPowerModel](#rfpowermodel)
   - [XGBPowerModel](#xgbpowermodel)
   - [Trainer](#trainer)
   - [Evaluator](#evaluator)
   - [TrainingVisualizer](#trainingvisualizer)
   - [TrainingExporter](#trainingexporter)
4. [Execution Flow](#execution-flow)
5. [Configuration Reference](#configuration-reference)
6. [Data Pipeline Internals](#data-pipeline-internals)
7. [Model Backend Details](#model-backend-details)
8. [Adding a New Model](#adding-a-new-model)
9. [Outputs and Artefacts](#outputs-and-artefacts)

---

## High-Level Architecture

```
main.py
  │
  ├── Stage 1: DataPipeline.build()
  │     ├── Load & sort CSV
  │     ├── Derive cyclical features (sin/cos)
  │     ├── Add is_weekend flag
  │     ├── Resolve feature columns (whitelist or auto-detect)
  │     ├── Add lag target features
  │     ├── Sliding window → [N, seq_len, F]
  │     ├── Chronological train/val/test split
  │     ├── StandardScaler fit on train only
  │     ├── Build PyTorch DataLoaders  ← LSTM path
  │     └── Build flat arrays [N, F] or [N, seq_len*F]  ← sklearn path
  │
  ├── Stage 2: _build_model()
  │     └── Dispatches on config["model"]["type"]
  │           "lstm" → LSTMPowerModel
  │           "rf"   → RFPowerModel
  │           "xgb"  → XGBPowerModel
  │
  ├── Stage 3: Training
  │     ├── LSTM  → Trainer.fit(train_loader, val_loader)
  │     └── RF/XGB → model.fit(X_train_flat, y_train_flat, ...)
  │
  ├── Stage 4: Evaluator
  │     ├── LSTM path → evaluate(test_loader)   [iterates DataLoader]
  │     └── Flat path → evaluate_flat(X_test, y_test)
  │
  ├── Stage 4b: ONNX/JSON Export (sklearn models only)
  │
  ├── Stage 5: TrainingVisualizer
  │     ├── plot_loss_curve(history)
  │     └── plot_predictions(y_true, y_pred)
  │
  └── Stage 6: TrainingExporter
        ├── Normalisation params (mean/std txt files)
        ├── Feature names list
        ├── Test set CSV (denormalised, for C++ testbench)
        ├── Training log CSV (per-epoch)
        └── Training report TXT
```

The two training paths diverge only at Stage 3. Stages 4–6 receive the same interface regardless of backend.

---

## Directory Structure

```
.
├── main.py                  # Entrypoint; orchestrates all stages
├── base_model.py            # Abstract base class for all models
├── data_pipeline.py         # Feature engineering, windowing, normalisation
├── trainer.py               # PyTorch training loop (LSTM only)
├── evaluator.py             # Inference + metric computation
├── visualizer.py            # Loss curve and prediction plots
├── exporter.py              # Artefact persistence
├── model_lstm.py            # BiLSTM implementation
├── model_rf.py              # Random Forest implementation
├── model_xgb.py             # XGBoost implementation
├── config_lstm.json         # LSTM run configuration
├── config_random_forest.json
└── config_xgb.json
```

---

## Component Reference

### DataPipeline

**File:** `data_pipeline.py`

The single source of truth for all data preparation. Configurable entirely through the JSON config; no column names are hardcoded.

**Key responsibilities:**

- Timestamp auto-detection (heuristic column name match → parse attempt → fallback to row order)
- Cyclical feature generation: for each `{accessor, period}` entry in `auto_cyclical`, computes `sin(2π·val/period)` and `cos(2π·val/period)` from the timestamp column's `.dt` accessor
- Lag feature injection: shifts the target column by each step in `lag_target_steps`, drops the NaN head rows
- Feature resolution: explicit whitelist (`feature_columns`) or auto-detect all numeric columns minus `exclude_columns`
- Sliding window construction using `np.lib.stride_tricks.as_strided` — zero-copy view over the feature matrix, then `.copy()` to own the memory
- **Strictly chronological** train/val/test split (no shuffling before split)
- `StandardScaler` fitted on the training partition only; applied to val and test to prevent leakage
- Two output representations exposed post-`build()`:
  - `DataLoader` triples wrapping `[N, seq_len, F]` tensors — consumed by the LSTM
  - `X_*_flat` arrays: either last-timestep `[N, F]` (default) or full flattened window `[N, seq_len·F]` (when `rf_flatten_window=True`) — consumed by RF and XGB

**Public state after `build()`:**

| Attribute | Type | Description |
|---|---|---|
| `normalizer` | `Normalizer` | Fitted scaler; used by Evaluator and Exporter |
| `n_features` | `int` | Column count in the sequence tensor |
| `feature_cols` | `list[str]` | Resolved base feature names |
| `flat_feature_names` | `list[str]` | Column names for flat arrays (`feat_lagN` format) |
| `X_*_flat`, `y_*_flat` | `np.ndarray` | Normalised flat arrays for train/val/test |

---

### BaseModel

**File:** `base_model.py`

Abstract base class enforcing the model contract. Every backend must implement:

```python
predict(X: np.ndarray) -> np.ndarray   # [N, F] → [N], normalised space
fit(X_train, y_train, X_val, y_val) -> dict   # returns history dict
save(path: str)
load(path: str)
summary()
from_config(config, n_features) -> BaseModel   # classmethod
```

The `predict` contract specifies a flat `[N, F]` input regardless of backend. Each model handles any internal reshaping (e.g. LSTM expands to `[N, seq_len, F]`). This uniformity means `Evaluator`, `Visualizer`, and `Exporter` are never aware of which model is running.

The `fit` return value must be a `dict` with at least `best_val_loss`. Additional keys (`best_epoch`, `train_loss`, `val_loss`, `lr_history`, `training_time_s`, `n_trees_used`) are used by Exporter and Visualizer if present.

---

### LSTMPowerModel

**File:** `model_lstm.py`

Bidirectional LSTM with a two-layer feedforward head.

**Architecture:**

```
Input: [batch, seq_len, n_features]
    │
    ▼
BiLSTM (2 layers, hidden=64/dir, inter-layer dropout=0.3)
    │  Concat final hidden states: hidden[-2] ‖ hidden[-1]
    │  Output dim: 128 (64 × 2 directions)
    ▼
LayerNorm(128)
    ▼
Dropout(0.3) → Linear(128 → 32) → GELU → Linear(32 → 1)
    ▼
Output: [batch, 1]  (normalised target)
```

Weight initialisation:
- Input-hidden weights: Xavier uniform
- Hidden-hidden weights: orthogonal (standard for RNNs to preserve gradient norms)
- LSTM forget gate biases: initialised to 1.0 (prevents vanishing gradients at the start of training)
- FC weights: Xavier uniform

`LSTMPowerModel` inherits from both `BaseModel` and `nn.Module`. The `fit()` method is intentionally a stub — training is delegated to `Trainer` which manages DataLoaders, gradient clipping, and LR scheduling. The `predict()` method expands flat `[N, F]` input to `[N, seq_len, F]` by repeating along the time axis, enabling the LSTM to be called through the flat evaluation path if needed.

---

### RFPowerModel

**File:** `model_rf.py`

`sklearn.ensemble.RandomForestRegressor` wrapped in the `BaseModel` interface.

Notable behaviours:
- Persisted as `.pkl` (replaces `.pt` suffix in the save path) since RF has no PyTorch state dict
- Feature importance printed at the end of `fit()` as a ranked bar chart in the terminal
- ONNX export via `skl2onnx` (optional dependency) to `rf_model.onnx`; falls back gracefully if not installed
- ONNX validation runs a 4-sample sanity check comparing `sklearn.predict` vs ORT output; warns if max absolute delta exceeds 1.0

The `history` dict returned by `fit()` contains single-entry `train_loss` and `val_loss` lists (RF has no epochs), satisfying the downstream interface without special-casing.

---

### XGBPowerModel

**File:** `model_xgb.py`

`xgboost.XGBRegressor` wrapped in the `BaseModel` interface.

Key differences from RF:
- Native early stopping: `early_stopping_rounds` is passed directly to `xgb.fit(eval_set=...)`. Training halts when validation RMSE does not improve for `N` consecutive rounds. The best iteration is automatically selected for `predict()`.
- The full per-round RMSE history from `evals_result()` is converted to MSE and returned as `train_loss`/`val_loss` lists — the same shape as the LSTM history — allowing `Visualizer.plot_loss_curve` to render a convergence curve.
- Model export: XGBoost's ONNX support is limited. The primary portable format is XGBoost JSON (`xgb_model.json`), loadable by any XGBoost ≥ 1.0 binding including C++. Universal Binary JSON (`.ubj`) is also written. True ONNX protobuf export is attempted via `onnxmltools` if installed.

---

### Trainer

**File:** `trainer.py`

PyTorch training loop for `LSTMPowerModel` (and any future `nn.Module` model). Not used by sklearn backends.

**LR schedule:**

The scheduler is `CosineAnnealingWarmRestarts(T_0=15, T_mult=2, eta_min=1e-6)` with a manual linear warmup phase prepended:

- **Epochs 1–5 (warmup):** LR ramps linearly from `lr/warmup_epochs` to `base_lr`. The cosine scheduler is bypassed during this window to avoid the large gradient step at epoch 1 that can lock the model into a shallow minimum.
- **Epochs 6+:** Cosine schedule takes over. First restart at epoch 20 (T_0=15 post-warmup), doubling period thereafter (T_mult=2 → next restarts at 50, 110, ...).

Checkpointing saves the best model by validation MSE. Early stopping fires after `patience` epochs without improvement. The final model state (which may not be the best) is also saved separately as `final_model.pt`.

Other hyperparameters from prior versions that were changed:
- Batch size: 64 → 256 (smoother gradient estimates)
- Gradient clip norm: 1.0 → 0.5 (tighter constraint on early noisy updates)
- Weight decay: 1e-5 → 5e-4 (stronger L2 regularisation)

---

### Evaluator

**File:** `evaluator.py`

Two inference paths, selected by the caller in `main.py`:

- `evaluate(test_loader)`: iterates a PyTorch `DataLoader`, calls `model.forward()` directly. Used for LSTM.
- `evaluate_flat(X_test, y_test)`: calls `model.predict(X)`. Used for RF and XGB.

Both paths inverse-transform predictions and ground truth through `Normalizer.inverse_transform_y()` before computing metrics, so all reported values are in original watts.

**Metrics computed:**

| Metric | Formula |
|---|---|
| RMSE | `√mean((y_true - y_pred)²)` |
| MAE | `mean(|y_true - y_pred|)` |
| MAPE | `mean(|y_true - y_pred| / y_true) × 100` (zero targets masked) |
| R² | `1 - SS_res / SS_tot` |

---

### TrainingVisualizer

**File:** `visualizer.py`

Produces two PNG files:

**`loss_curve.png`** — two panels:
- Train vs validation MSE over epochs, with a vertical marker at the best epoch
- Learning rate schedule on a log-y axis

**`predictions.png`** — two panels:
- Time series: first 500 test samples, actual vs predicted
- Scatter: full test set predicted vs actual, with a perfect-fit diagonal and ±5% error band

For RF (single-epoch history), `plot_loss_curve` renders a degenerate but valid single-point chart. `main.py` skips the loss curve call entirely for sklearn models since it carries no information; only `plot_predictions` is called.

---

### TrainingExporter

**File:** `exporter.py`

Persists all artefacts required by downstream consumers (C++ SystemC-AMS testbench, model registry, analysis notebooks).

For sklearn models with `rf_flatten_window=True`, the normalisation parameter vectors are tiled from `[F]` to `[seq_len·F]` using `np.repeat` in feature-major order — matching the column ordering produced by `_flatten_window` — so the C++ testbench can apply the same `StandardScaler` transformation without knowing about the windowing.

**Artefacts written:**

| File | Content |
|---|---|
| `norm_features_mean.txt` | Feature scaler means (tiled for flat models) |
| `norm_features_std.txt` | Feature scaler standard deviations |
| `norm_target_params.txt` | `[target_mean, target_std]` |
| `feature_names.txt` | One feature name per line |
| `test_set.csv` | Denormalised test features + target |
| `training_log.csv` | Per-epoch `train_loss`, `val_loss`, `lr` |
| `training_report.txt` | Human-readable config + metrics summary |

---

## Execution Flow

### LSTM path

```
DataPipeline.build()
    → (train_loader, val_loader, test_loader)

LSTMPowerModel.from_config()
    → model.to(device)

Trainer(model, config, device).fit(train_loader, val_loader)
    → history dict
    → best_model.pt saved on each val improvement

model.load_state_dict(torch.load("best_model.pt"))
Evaluator.evaluate(test_loader)
    → (y_true, y_pred) in original scale
    → metrics dict

TrainingVisualizer.plot_loss_curve(history)
TrainingVisualizer.plot_predictions(y_true, y_pred)

TrainingExporter.export_all(normalizer, history, metrics, config)
```

### RF / XGB path

```
DataPipeline.build()
    → (train_loader, val_loader, test_loader)  [unused]
    → pipeline.X_*_flat, pipeline.y_*_flat

RFPowerModel.from_config() | XGBPowerModel.from_config()

model.fit(X_train_flat, y_train_flat, X_val_flat, y_val_flat)
    → history dict

Evaluator.evaluate_flat(X_test_flat, y_test_flat)
    → (y_true, y_pred), metrics dict

model.export_onnx(n_features)

TrainingVisualizer.plot_predictions(y_true, y_pred)

model.save("best_model.pt")   # writes .pkl, ignores .pt extension
TrainingExporter.export_all(..., X_test=X_test_flat, y_test=y_test_flat)
```

---

## Configuration Reference

All three configs share the same schema. Keys marked `(opt)` are optional.

### `paths`

| Key | Description |
|---|---|
| `dataset` | Path to the input CSV |
| `output_dir` | Directory for all output artefacts |

### `data`

| Key | Default | Description |
|---|---|---|
| `target_column` | — | Required. Column name of the regression target |
| `exclude_columns` | `[]` | Columns blacklisted from auto-detected features |
| `feature_columns` | auto | (opt) Explicit whitelist; disables auto-detection |
| `timestamp_column` | auto | (opt) Override timestamp column name |
| `auto_cyclical` | `[]` | List of `{accessor, period}` for sin/cos encoding |
| `add_is_weekend` | `false` | Adds binary `is_weekend` feature |
| `lag_target_steps` | `[]` | Target lag offsets in timesteps (e.g. `[1, 2, 6, 12]`) |
| `rf_flatten_window` | `false` | Flatten `[N, S, F]` → `[N, S·F]` for sklearn models |
| `sequence_length` | `12` | Sliding window width in timesteps |
| `test_size` | `0.15` | Fraction of data for test split |
| `val_size` | `0.15` | Fraction of data for validation split |

### `model` — LSTM

| Key | Description |
|---|---|
| `type` | `"lstm"` |
| `hidden_size` | LSTM hidden units per direction |
| `num_layers` | Stacked LSTM layer count |
| `dropout` | Inter-layer and head dropout rate |
| `bidirectional` | Whether to use BiLSTM |

### `model` — Random Forest

| Key | Description |
|---|---|
| `type` | `"rf"` |
| `n_estimators` | Number of trees |
| `max_depth` | Maximum tree depth |
| `min_samples_leaf` | Minimum samples per leaf node |
| `max_features` | Feature subset strategy (e.g. `"sqrt"`) |
| `rf_exclude_cols` | Per-model column exclusions (applied on top of data exclusions) |

### `model` — XGBoost

| Key | Description |
|---|---|
| `type` | `"xgb"` |
| `n_estimators` | Upper bound on boosting rounds (early stopping applies) |
| `max_depth` | Maximum tree depth |
| `learning_rate` | Boosting shrinkage factor |
| `subsample` | Row subsampling ratio per tree |
| `colsample_bytree` | Feature subsampling ratio per tree |
| `min_child_weight` | Minimum sum of instance weights per leaf |
| `early_stopping_rounds` | Patience for native early stopping |
| `reg_alpha` / `reg_lambda` | L1 / L2 regularisation coefficients |
| `tree_method` | XGBoost tree construction algorithm (`"hist"` recommended) |

### `training`

| Key | Scope | Description |
|---|---|---|
| `epochs` | LSTM | Maximum training epochs |
| `batch_size` | All | DataLoader batch size (sklearn models use this for DataPipeline only) |
| `learning_rate` | LSTM | Initial LR for Adam |
| `weight_decay` | LSTM | L2 regularisation in Adam |
| `grad_clip_norm` | LSTM | Max gradient norm for clipping |
| `early_stopping_patience` | LSTM | Epochs without val improvement before stopping |
| `warmup_epochs` | LSTM | Linear LR warmup duration |
| `lr_scheduler` | LSTM | `CosineAnnealingWarmRestarts` params: `T_0`, `T_mult`, `eta_min` |

---

## Data Pipeline Internals

### Windowing

Sequences are constructed with a zero-copy stride trick over the raw feature matrix:

```python
X = np.lib.stride_tricks.as_strided(
    features,
    shape   = (n - seq_len, seq_len, n_features),
    strides = (row_stride, row_stride, item_stride),
).copy()
y = target[seq_len : n - seq_len + seq_len]
```

Each row `X[i]` is the window `features[i : i+seq_len]` and `y[i]` is `target[i + seq_len]`, giving a one-step-ahead prediction task by default.

### Flat window layout

When `rf_flatten_window=True`, the `[N, S, F]` tensor is transposed and reshaped to `[N, F·S]` in **feature-major** order:

```
feat0_lag(S-1), feat0_lag(S-2), ..., feat0_lag0,
feat1_lag(S-1), ..., feat1_lag0,
...
```

`lag0` = most recent timestep, `lag(S-1)` = oldest. This ordering is mirrored in the tiled normalisation parameters written by `TrainingExporter`.

### Normalisation

`StandardScaler` is fitted exclusively on the training partition (rows 0 to `n_train-1` of the sequence array, which corresponds to rows 0 to `n_train + seq_len - 1` of the raw CSV). The scaler is applied to validation and test sets using the training statistics only.

For 3D tensors `[N, S, F]`, `Normalizer.transform_X` temporarily reshapes to `[N·S, F]`, applies the scaler, then reshapes back — so the same per-feature mean/std are applied across all timestep positions.

---

## Model Backend Details

### Why BiLSTM over unidirectional LSTM?

The BiLSTM processes each sequence both forward and backward, concatenating the final hidden states from both directions. For time-series forecasting, the backward pass sees future context within the input window (not beyond the window boundary), which helps the model learn patterns that are symmetric or anti-causal within the sequence — e.g. detecting whether a measurement is a local peak.

### Why XGBoost typically outperforms RF on this dataset?

Random Forest builds each tree independently on a bootstrap sample (bagging). XGBoost builds trees sequentially, each fitting the residuals of the ensemble so far (boosting). For datasets with strong autoregressive signals — where lag features dominate importance — boosting captures the residual structure more efficiently per tree. Empirically this yields lower RMSE with fewer trees at the cost of a more sensitive hyperparameter space.

### LSTM vs sklearn feature representation

| | LSTM | RF / XGB |
|---|---|---|
| Input to model | `[N, seq_len, F]` 3D tensor | `[N, seq_len·F]` or `[N, F]` flat array |
| Temporal structure | Encoded in the LSTM hidden state across the time axis | Encoded structurally via lag columns and flattened window |
| Temporal context | Full sequence, all timesteps processed sequentially | All lags present simultaneously as independent features |

---

## Adding a New Model

Four steps are required:

**1.** Create `model_xxx.py` implementing `BaseModel`. The minimum required methods are `predict`, `fit`, `save`, `load`, `summary`, and `from_config`.

**2.** Add an entry to `MODEL_REGISTRY` in `main.py`:

```python
MODEL_REGISTRY: dict[str, dict] = {
    "lstm": {"pytorch": True},
    "rf":   {"pytorch": False},
    "xgb":  {"pytorch": False},
    "xxx":  {"pytorch": False},   # add this
}
```

**3.** Add a dispatch branch in `_build_model()`:

```python
if mtype == "xxx":
    from model_xxx import XXXModel
    return XXXModel.from_config(config, n_features)
```

**4.** Add a config file `config_xxx.json` with `"model": {"type": "xxx", ...}`.

If the model uses PyTorch (`"pytorch": True`), set the flag accordingly and ensure `fit()` raises `NotImplementedError` (as `LSTMPowerModel` does) — `Trainer` will handle training. If it is a non-PyTorch model, implement the full training loop in `fit()` returning the standard history dict.

The Evaluator, Visualizer, and Exporter require no changes.

---

## Outputs and Artefacts

All artefacts are written to `config["paths"]["output_dir"]`.

| File | Generated by | Purpose |
|---|---|---|
| `best_model.pt` / `.pkl` | Trainer / model.save() | Best checkpoint (by val MSE) for downstream inference |
| `final_model.pt` | Trainer | State at training termination (may differ from best) |
| `xgb_model.json` / `.ubj` | XGBPowerModel | Portable XGBoost model for C++ or other runtimes |
| `rf_model.onnx` / `xgb_model.onnx` | model.export_onnx() | ONNX graph for ORT inference |
| `norm_features_mean.txt` | TrainingExporter | Feature means for inference-time normalisation |
| `norm_features_std.txt` | TrainingExporter | Feature standard deviations |
| `norm_target_params.txt` | TrainingExporter | Target mean and std for inverse transform |
| `feature_names.txt` | TrainingExporter | Ordered feature list for C++ testbench |
| `test_set.csv` | TrainingExporter | Denormalised test split for external evaluation |
| `training_log.csv` | TrainingExporter | Per-epoch losses and LR (LSTM: all epochs; RF: 1 row; XGB: all rounds) |
| `training_report.txt` | TrainingExporter | Human-readable config dump + final metrics |
| `loss_curve.png` | TrainingVisualizer | Train/val MSE and LR schedule over epochs |
| `predictions.png` | TrainingVisualizer | Time series and scatter of test set predictions |

---

## Usage

```bash
# LSTM
python main.py --config config_lstm.json

# Random Forest
python main.py --config config_random_forest.json

# XGBoost
python main.py --config config_xgb.json
```

Default config path is `config.json` if `--config` is omitted.