# LSTM Power Consumption Forecasting Pipeline

Modular, config-driven training pipeline for a **bidirectional LSTM** that forecasts Zone 1 power consumption in the Tetuan City dataset. Reads the cleaned CSV produced by the preprocessing pipeline and outputs a trained model, normalisation parameters, diagnostic plots, and a plain-text report.

---

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [Quick Start](#2-quick-start)
3. [Configuration Reference](#3-configuration-reference)
4. [Pipeline Stages](#4-pipeline-stages)
5. [Model Architecture](#5-model-architecture)
6. [Outputs](#6-outputs)
7. [Class Reference](#7-class-reference)
8. [Design Decisions](#8-design-decisions)
9. [Extending the Pipeline](#9-extending-the-pipeline)
10. [Dependencies](#10-dependencies)

---

## 1. Project Structure

```
lstm_training/
│
├── config.json          # Single source of truth for all parameters
├── main.py              # Orchestrator — runs all 6 stages in order
│
├── data_pipeline.py     # Stage 1: load → sequence → normalise → split → DataLoaders
├── model.py             # Stage 2: BiLSTM architecture
├── trainer.py           # Stage 3: training loop, early stopping, checkpointing
├── evaluator.py         # Stage 4: test-set inference + RMSE / MAE / MAPE / R²
├── visualizer.py        # Stage 5: loss curves + prediction plots
├── exporter.py          # Stage 6: normalisation params, training log, report
│
└── training_output/     # Created automatically on first run
    ├── best_model.pt
    ├── final_model.pt
    ├── norm_features_mean.txt
    ├── norm_features_std.txt
    ├── norm_target_params.txt
    ├── training_log.csv
    ├── loss_curve.png
    ├── predictions.png
    └── training_report.txt
```

---

## 2. Quick Start

**Prerequisites** — run the preprocessing pipeline first so that `cleaned_power_data.csv` exists.

**Install**

```bash
pip install torch numpy pandas scikit-learn matplotlib tqdm
```

**Configure** — set the dataset path in `config.json`:

```json
"paths": {
  "dataset":    "../preprocessing_phase_output/cleaned_power_data.csv",
  "output_dir": "./training_output"
}
```

**Run**

```bash
python main.py

# Custom config
python main.py --config ../configs/experiment_01.json
```

**Expected console output (abbreviated)**

```
======================================================================
  LSTM POWER FORECASTING  |  2026-05-19 10:00:00
======================================================================
[Config] Dataset  : ../preprocessing_phase_output/cleaned_power_data.csv
[Device] CPU  ⚠ training will be slow for large datasets

STAGE 1 — Data Pipeline
[DataPipeline] Loaded 52,416 rows | 2017-01-01 → 2017-12-30
[DataPipeline] Features selected (11): [temp_outdoor, humidity, ...]
[DataPipeline] Sequences: X=(52391, 24, 11)  y=(52391,)
[DataPipeline] Split → train=36,673  val=7,859  test=7,859

STAGE 2 — Model
  Architecture  : BiLSTM | Hidden: 128 | Layers: 2 | Params: 396,929

STAGE 3 — Training
  ✓ Epoch   1 | train=0.87432 val=0.74218  ← best saved
  ✓ Epoch   3 | train=0.61201 val=0.52847  ← best saved
  ...
  Early stopping triggered at epoch 31

STAGE 4 — Evaluation
  RMSE  : 1823.42 W
  MAE   : 1204.17 W
  MAPE  : 5.81 %
  R²    : 0.9412

======================================================================
  PIPELINE COMPLETE  |  182.3 s
======================================================================
```

---

## 3. Configuration Reference

All behaviour is controlled by `config.json`. You should never need to edit any Python file for routine changes.

```jsonc
{
  // ── Paths ──────────────────────────────────────────────────────────
  "paths": {
    "dataset":    "../preprocessing_phase_output/cleaned_power_data.csv",
    "output_dir": "./training_output"
  },

  // ── Data ───────────────────────────────────────────────────────────
  "data": {
    "timestamp_column": "timestamp",
    "target_column":    "zone1_power",
    "feature_columns": [          // all must exist in the cleaned CSV
      "temp_outdoor", "humidity", "wind_speed",
      "solar_rad", "rainfall",
      "zone2_power", "zone3_power",
      "hour_sin", "hour_cos", "dow_sin", "dow_cos"
    ],
    "sequence_length": 24,        // lookback window (timesteps = 4 hours at 10-min res)
    "test_size":       0.15,      // fraction of total samples held out for testing
    "val_size":        0.15,      // fraction held out for validation
    "random_seed":     42
  },

  // ── Model ──────────────────────────────────────────────────────────
  "model": {
    "hidden_size":  128,          // LSTM hidden units per direction
    "num_layers":   2,            // stacked LSTM layers
    "dropout":      0.2,          // applied between LSTM layers and in the FC head
    "bidirectional": true
  },

  // ── Training ───────────────────────────────────────────────────────
  "training": {
    "epochs":             50,
    "batch_size":         64,
    "learning_rate":      0.001,
    "weight_decay":       1e-5,   // L2 regularisation
    "grad_clip_norm":     1.0,    // gradient clipping threshold
    "early_stopping_patience": 15,
    "lr_scheduler": {
      "type":    "ReduceLROnPlateau",
      "patience": 10,
      "factor":   0.5,            // LR multiplied by this on plateau
      "min_lr":   1e-6
    }
  },

  // ── Output filenames (all written inside output_dir) ───────────────
  "outputs": {
    "best_model_filename":      "best_model.pt",
    "final_model_filename":     "final_model.pt",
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

### Common adjustments

| Goal | Key to change |
|---|---|
| Longer lookback | `data.sequence_length` → `48` (8 h) |
| Predict a different zone | `data.target_column` → `"zone2_power"` |
| Faster training (fewer params) | `model.hidden_size` → `64`, `model.num_layers` → `1` |
| More aggressive regularisation | `model.dropout` → `0.4`, `training.weight_decay` → `1e-4` |
| Longer patience | `training.early_stopping_patience` → `25` |
| Higher resolution output | change `dpi` inside `TrainingVisualizer.plot_*()` |

---

## 4. Pipeline Stages

### Stage 1 — `DataPipeline`

Five sequential sub-steps:

**Load** — reads the cleaned CSV, parses and sorts by `timestamp`. Any feature column listed in config but absent from the CSV is reported and skipped gracefully.

**Sequence builder** — converts the flat time series into sliding-window supervised pairs using array slicing (no Python loop, fast on large datasets):
```
X[i] = features[i : i + seq_len]     shape [seq_len, n_features]
y[i] = target[i + seq_len]            scalar
```

**Split** — chronological, non-shuffled, preserving temporal order:
```
|─── train (70%) ───|── val (15%) ──|── test (15%) ──|
```
Shuffling is intentionally avoided so the model never sees future data during training — a common error in time-series ML.

**Normalise** — `StandardScaler` is fitted exclusively on the training split, then applied to all three. Two scalers: one for features (flattened across the seq dimension), one for the target. This prevents data leakage.

**DataLoaders** — wraps numpy arrays in `PowerDataset` (a thin `torch.utils.data.Dataset`) and returns three `DataLoader` objects. Training loader is shuffled at the batch level; val/test are not.

### Stage 2 — `LSTMPowerModel`

Builds the model from config. See [Model Architecture](#5-model-architecture).

### Stage 3 — `Trainer`

The training loop, fully encapsulated:

- Adam optimiser with configurable LR and weight decay
- `ReduceLROnPlateau` scheduler — halves LR after N epochs of no val improvement
- Gradient clipping (`clip_grad_norm_`) — stabilises training, especially early on
- Best-model checkpointing — saves `best_model.pt` whenever val MSE improves
- Early stopping — stops training after `patience` epochs with no improvement
- Per-epoch loss is logged to `history` dict for plotting

### Stage 4 — `Evaluator`

Loads `best_model.pt`, runs inference on the test loader, inverse-transforms predictions back to original scale (W), then computes:

| Metric | Formula | Scale |
|---|---|---|
| MSE | mean((y−ŷ)²) | normalised |
| RMSE | √MSE | original (W) |
| MAE | mean(|y−ŷ|) | original (W) |
| MAPE | mean(|y−ŷ|/y) × 100 | % |
| R² | 1 − SS_res/SS_tot | dimensionless |

### Stage 5 — `TrainingVisualizer`

Two figures:

`loss_curve.png` — train/val MSE over epochs (best epoch marked) + LR schedule on a log scale.

`predictions.png` — first 500 test samples as a time series overlay (actual vs predicted) + scatter plot of predicted vs actual for the full test set with a ±5% error band.

### Stage 6 — `TrainingExporter`

Saves six artefacts to `output_dir`:

- `norm_features_mean.txt` / `norm_features_std.txt` — feature scaler params needed for real-time inference in SystemC
- `norm_target_params.txt` — `[target_mean, target_std]` needed to convert model output back to watts
- `training_log.csv` — per-epoch train loss, val loss, LR
- `training_report.txt` — full plain-text summary of config, training outcome, and test metrics

---

## 5. Model Architecture

```
Input: [batch, seq_len=24, n_features=11]
        │
        ▼
BiLSTM (2 layers, hidden=128, dropout=0.2)
        │
        ├── forward hidden state  [-2]  [batch, 128]
        └── backward hidden state [-1]  [batch, 128]
                │
                ▼ concatenate
        [batch, 256]
                │
                ▼
        Dropout(0.2)
        Linear(256 → 64) + ReLU
        Dropout(0.2)
        Linear(64 → 32) + ReLU
        Linear(32 → 1)
                │
                ▼
        Output: [batch, 1]  (normalised power)
```

**Why bidirectional?** Even though the task is forecasting (causal), training on the historical sequence benefits from the backward pass over the context window. Inference remains causal because the input window is always past data.

**Weight initialisation** — FC layers use Xavier uniform; LSTM input weights use Xavier, recurrent weights use orthogonal (reduces vanishing gradients). Forget-gate biases are initialised to 1.0 (standard LSTM best practice).

**Parameter count** (default config): ~397,000 trainable parameters.

---

## 6. Outputs

```
training_output/
│
├── best_model.pt               Weights at lowest val MSE epoch
├── final_model.pt              Weights at last epoch (may not be best)
│
├── norm_features_mean.txt      Feature StandardScaler means (11 values)
├── norm_features_std.txt       Feature StandardScaler stds  (11 values)
├── norm_target_params.txt      [target_mean, target_std] for zone1_power
│
├── training_log.csv            epoch / train_loss / val_loss / lr
│
├── loss_curve.png              Train vs val MSE + LR schedule
├── predictions.png             Time series + scatter for test set
│
└── training_report.txt         Full plain-text summary
```

**Loading the model for inference:**

```python
import torch
import numpy as np
from model import LSTMPowerModel

# Rebuild the model architecture
model = LSTMPowerModel(input_size=11, hidden_size=128, num_layers=2)
model.load_state_dict(torch.load("training_output/best_model.pt"))
model.eval()

# Load normalisation params
feat_mean = np.loadtxt("training_output/norm_features_mean.txt")
feat_std  = np.loadtxt("training_output/norm_features_std.txt")
tgt_mean, tgt_std = np.loadtxt("training_output/norm_target_params.txt")

# Normalise input, run inference, denormalise output
x_norm = (x_raw - feat_mean) / feat_std          # [seq_len, 11]
x_t    = torch.FloatTensor(x_norm).unsqueeze(0)  # [1, seq_len, 11]
with torch.no_grad():
    y_norm = model(x_t).item()
y_watts = y_norm * tgt_std + tgt_mean
```

---

## 7. Class Reference

| Class | File | Public method | Signature |
|---|---|---|---|
| `DataPipeline` | `data_pipeline.py` | `build()` | `() → (DataLoader, DataLoader, DataLoader)` |
| `PowerDataset` | `data_pipeline.py` | `__getitem__` | standard Dataset |
| `Normalizer` | `data_pipeline.py` | `fit / transform_X / transform_y / inverse_transform_y` | numpy arrays |
| `LSTMPowerModel` | `model.py` | `forward(x)` | `[B,S,F] → [B,1]` |
| `LSTMPowerModel` | `model.py` | `from_config(config, input_size)` | class method |
| `Trainer` | `trainer.py` | `fit(train_loader, val_loader)` | `→ dict (history)` |
| `Evaluator` | `evaluator.py` | `evaluate(test_loader)` | `→ dict (metrics)` |
| `TrainingVisualizer` | `visualizer.py` | `plot_loss_curve(history)` | `→ str (path)` |
| `TrainingVisualizer` | `visualizer.py` | `plot_predictions(y_true, y_pred)` | `→ str (path)` |
| `TrainingExporter` | `exporter.py` | `export_all(normalizer, history, metrics, config)` | `→ dict (paths)` |

---

## 8. Design Decisions

**Chronological split, not random** — `train_test_split(shuffle=True)` on a time series leaks future information into training. The pipeline uses a strict forward split: train → val → test in time order.

**Fit normaliser on train only** — fitting the scaler on the full dataset leaks val/test statistics into training. The `Normalizer` class enforces this by design: `fit()` accepts only the training arrays.

**Many-to-one, not many-to-many** — we predict one future timestep (t+1) from a sequence of 24 past timesteps. This matches the problem framing (point forecast) and avoids complications from sequence-to-sequence training.

**Gradient clipping** — LSTM training is prone to gradient explosion, especially early in training. Clipping to norm 1.0 is a standard safeguard.

**Separate best vs final model** — `best_model.pt` holds the checkpoint with the lowest validation MSE, which is what you want for inference. `final_model.pt` holds the last epoch's weights and is useful for resuming training.

---

## 9. Extending the Pipeline

### Change the target zone

```json
"data": { "target_column": "zone2_power" }
```

### Add a new feature

Add the column name to `config.json`:
```json
"feature_columns": [..., "total_power"]
```
The column must exist in `cleaned_power_data.csv`. No Python changes required.

### Add a GRU alternative

Create `model_gru.py` with a `GRUPowerModel` class following the same `from_config()` / `forward()` interface, then swap the import in `main.py`. All other stages are model-agnostic.

### Run multiple experiments

Maintain one config file per experiment and pass it with `--config`:

```bash
python main.py --config configs/experiment_bidir_128.json
python main.py --config configs/experiment_unidir_64.json
```

---

## 10. Dependencies

Python ≥ 3.10 (uses `tuple[...]` type hints). PyTorch ≥ 2.0 recommended.

```bash
pip install torch numpy pandas scikit-learn matplotlib tqdm
```

| Package | Used for |
|---|---|
| `torch` | Model, DataLoader, training loop, GPU support |
| `numpy` | Sequence building, metric computation |
| `pandas` | CSV loading and training log |
| `scikit-learn` | `StandardScaler` for normalisation |
| `matplotlib` | Loss curves and prediction plots |
| `tqdm` | Training progress bar |

---
