# Power Consumption Forecasting → SystemC-AMS Deployment

End-to-end engineering documentation for a three-stage pipeline that takes raw
time-series power data, trains interchangeable ML models, and deploys them inside
a SystemC-AMS virtual hardware simulation via ONNX.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Stage 0 — Preprocessing](#2-stage-0--preprocessing)
3. [Stage 1 — Model Training](#3-stage-1--model-training)
4. [Stage 3 — SystemC-AMS Deployment](#4-stage-3--systemc-ams-deployment)
5. [The Contract Between Stages](#5-the-contract-between-stages)
6. [Validation Architecture](#6-validation-architecture)
7. [Extending the System](#7-extending-the-system)
8. [Known Weaknesses & Limitations](#8-known-weaknesses--limitations)
9. [Results](#9-results)

---

## 1. System Overview

The project is a **virtual hardware-in-the-loop (VHIL)** power estimation pipeline.
A machine-learning model is trained offline on historical data, exported to ONNX,
and then executed *inside* a SystemC-AMS timed dataflow (TDF) simulation — the same
environment that models the rest of the virtual platform. This lets a power model
run in lockstep with a cycle/time-accurate hardware simulation.

### Three stages, three directories

```
00_preprocessing_data/      Raw CSV → cleaned, feature-engineered CSV
01_offline_phase/           Cleaned CSV → trained model + ONNX + artifacts
03_embed_into_SystemC_AMS/  ONNX + artifacts → SystemC-AMS TDF simulation
```

### Data flow

```
raw CSV
  │  [Stage 0: preprocessing]
  ▼
cleaned_power_data.csv  (features + cyclical encodings + target)
  │  [Stage 1: training]
  ▼
training_output_<model>/
  ├── <model>_model.onnx          inference graph
  ├── norm_features_mean.txt      per-column scaler means
  ├── norm_features_std.txt       per-column scaler stds
  ├── norm_target_params.txt      target mean + std
  ├── feature_names.txt           ordered feature column names
  └── test_set.csv                held-out evaluation data
  │  [Stage 3: deployment]
  ▼
SystemC-AMS TDF cluster
  AMS_DataSource → ML_Estimator_TDF → Sink_TDF
  │
  ▼
predictions.csv + metrics (MAE / RMSE / R² / P95)
```

### Design principles

The entire system is built around three principles that recur at every stage:

1. **Config-driven, not code-driven.** Dataset specifics (column names, feature
   sets, hyperparameters) live in JSON config files. The code is dataset-agnostic.
2. **Contract between stages.** Each stage produces artifacts in a documented
   format that the next stage consumes. The contract is enforced by runtime checks.
3. **Model-agnostic interfaces.** Adding a new model (RF → XGBoost → LSTM → …)
   touches one new file plus a registration line — never the shared infrastructure.

---

## 2. Stage 0 — Preprocessing

**Location:** `00_preprocessing_data/Tetuan_Dataset/`

Transforms the raw vendor CSV into a clean, feature-rich dataset ready for training.
This stage is the most dataset-specific by nature, but still config-driven.

### Pipeline stages

```
DataLoader      Read CSV, assign column names, parse timestamps (multi-format)
DataCleaner     Coerce numerics, drop NaN rows
FeatureEngineer Cyclical encodings, weekend flag, total power, contract check
DataAnalyzer    Statistical summaries (printed)
DataVisualizer  9-panel diagnostic figure
DataExporter    Write cleaned CSV + normalisation params + report
```

### Key design decision: the training contract

`FeatureEngineer._verify_contract()` checks that every column the training pipeline
expects is actually present before writing the CSV. This caught a real bug where
the preprocessing produced `day_of_week_sin` while training expected `dow_sin` — a
silent naming mismatch that would have failed downstream. The contract turns a
silent failure into a loud, early one with a precise error message.

### Cyclical encoding

Temporal features like `hour` are encoded as `(sin, cos)` pairs. A raw integer
treats hour 23 and hour 0 as maximally distant, but they are adjacent on the clock.
Projecting onto the unit circle preserves this circular proximity, which is critical
for any model that uses distance or linear relationships.

---

## 3. Stage 1 — Model Training

**Location:** `01_offline_phase/train_model/Tetuan_Dataset/`

A model-agnostic training pipeline. Model selection is driven entirely by
`config["model"]["type"]`. The same `DataPipeline`, `Evaluator`, `Visualizer`,
and `Exporter` serve every model type.

### Component architecture

```
main.py            Orchestrator + MODEL_REGISTRY + dispatch
  │
  ├── DataPipeline      Load, feature-engineer, normalise, split, window
  │
  ├── BaseModel         Abstract interface every model implements
  │     ├── LSTMPowerModel   (PyTorch, recurrent)
  │     ├── RFPowerModel     (sklearn, bagging)
  │     └── XGBPowerModel    (xgboost, boosting)
  │
  ├── Trainer           PyTorch training loop (LSTM only)
  ├── Evaluator         Metrics, two paths (DataLoader / flat array)
  ├── TrainingVisualizer  Loss curves + prediction plots
  └── TrainingExporter  Persist all deployment artifacts
```

### The BaseModel contract

Every model implements six methods:

```python
predict(X)                      [N, F] → [N]   (normalised space)
fit(X_tr, y_tr, X_va, y_va)     → history dict
save(path) / load(path)         persistence
summary()                       human-readable architecture print
from_config(config, n_features) classmethod constructor
```

The `fit()` history dict has a fixed schema (`train_loss`, `val_loss`,
`lr_history`, `best_epoch`, `best_val_loss`) so that `Evaluator`, `Visualizer`,
and `Exporter` work with any model without knowing its type. Models with no
epochs (RF) return single-element lists; this keeps the downstream code uniform.

### Two execution paths

`main.py`'s `MODEL_REGISTRY` declares whether each model is PyTorch-based:

```python
MODEL_REGISTRY = {
    "lstm": {"pytorch": True},    # uses DataLoaders + Trainer
    "rf":   {"pytorch": False},   # uses flat numpy arrays
    "xgb":  {"pytorch": False},
}
```

- **PyTorch path** (`_run_pytorch`): DataLoaders, gradient clipping, cosine LR
  schedule with warmup, checkpointing, early stopping via `Trainer`.
- **Sklearn path** (`_run_sklearn`): direct `model.fit()` on flat arrays, native
  early stopping (XGBoost), ONNX export.

### DataPipeline: dataset-agnostic data handling

The pipeline auto-detects almost everything:

| Concern | Behaviour |
|---|---|
| Timestamp column | Auto-detected by dtype, name heuristic, or parse attempt |
| Feature columns | All numeric columns except target/timestamp/excludes |
| Cyclical features | Generated from `auto_cyclical` config (sin/cos pairs) |
| Lag features | `lag_target_steps` adds `target_lagN` columns |
| Normalisation | StandardScaler fit on training split only (no leakage) |
| Split | Chronological 70/15/15 — never shuffled (time series) |

### The lag feature insight

The single most impactful design choice for tree models. Power consumption is
strongly autoregressive — the value at time *t* correlates heavily with *t-1*,
*t-2*, etc. The baseline RF with `sequence_length=1` (no temporal context)
achieved **R²=0.49**. Adding lag features `[1,2,3,6,12,36]` plus window
flattening lifted it to **R²=0.97**. The dominant feature importances in the
final model are all `zone1_power_lagN` terms, confirming this.

### Window flattening (the key C++ deployment detail)

When `rf_flatten_window=True`, the pipeline transforms each `[seq_len, F]` window
into a flat `[seq_len × F]` vector in **feature-major order**:

```
feat0_lag(S-1), feat0_lag(S-2), ..., feat0_lag0,
feat1_lag(S-1), ...
```

For `seq_len=12` and `F=18`, the model input is `216` dimensions. This matters
enormously for deployment: the ONNX model expects 216 inputs, and the C++ side
must replicate this exact layout. (See [section 5](#5-the-contract-between-stages).)

### Model comparison

| Model | Approach | R² | RMSE (W) | MAPE | Notes |
|---|---|---|---|---|---|
| RF (baseline) | seq_len=1, no lags | 0.49 | 4307 | 13.8% | No temporal context |
| RF (improved) | seq_len=12, lags | 0.97 | 984 | 2.37% | Lag features dominate |
| XGBoost | seq_len=12, lags | **0.98** | **755** | **1.78%** | Boosting > bagging here |

---

## 4. Stage 3 — SystemC-AMS Deployment

**Location:** `03_embed_into_SystemC_AMS/`

Runs the trained model inside a SystemC-AMS timed dataflow simulation. The whole
pipeline is one TDF cluster running at a single period (default 600 s, the 10-minute
Tetuan sampling interval). One tick = one sample.

### Module topology

```
[AMS_DataSource]   streams test samples onto TDF signals
      │  sca_out<FeatureVector>  features
      │  sca_out<double>         ground_truth
      │  sca_out<bool>           valid
      ▼
[ML_Estimator_TDF] runs ONNX inference per tick
      │  sca_out<double>  prediction
      │  sca_out<double>  ground_truth (pass-through)
      │  sca_out<double>  abs_error
      │  sca_out<bool>    ready
      ▼
[Sink_TDF]         logs CSV, accumulates metrics, prints summary
```

### File responsibilities

Every header has exactly one responsibility, making the system extensible:

| File | Responsibility |
|---|---|
| `feature_vector.h` | Runtime-sized `FeatureVector` (TDF signal payload) |
| `csv_loader.h` | Header-only CSV reader → `TestSample` |
| `norm_params.h` | Load + validate normalisation params (8 checks) |
| `onnx_predictor.h` | ONNX Runtime wrapper: normalise → infer → denormalise |
| `ams_data_source.h` | TDF source module |
| `ml_estimator_tdf.h` | TDF estimator module (owns the predictor) |
| `running_metrics.h` | Online metric accumulator (no SystemC dependency) |
| `sink_tdf.h` | TDF sink module (CSV + metrics) |
| `sim_config.h` | JSON config loader (zero external dependencies) |
| `testbench.h` | Wiring + pre/post-sim validation |
| `main.cpp` | CLI parsing + config merge + Testbench launch |

### Why a runtime-sized FeatureVector

The original code used `std::array<double, kNumFeatures>` with `kNumFeatures=11`
as a compile-time constant — locking the binary to one feature set. The redesigned
`FeatureVector` wraps a `std::vector<double>` sized at construction. SystemC-AMS
requires the payload type to be DefaultConstructible, CopyConstructible, and to
have `operator==` and `operator<<` (for tracing). All are provided. The dimension
flows in at runtime from the artifact files.

### Why the ONNXPredictor is SystemC-free

`ONNXPredictor` has no SystemC dependency — it operates on `std::vector<double>`
in and `double` out. This means it can be unit-tested standalone, and the TDF
module (`ML_Estimator_TDF`) merely owns one and forwards data to it. Separation
of the inference logic from the simulation plumbing.

### The Testbench pattern

`sc_main` is under 30 lines: parse CLI, load config, build a `Testbench`, call
`run()`. The `Testbench` owns all modules, signals, and wiring. This isolates
SystemC object lifetime management in one place and keeps `sc_main` declarative.

### Config system

A zero-dependency JSON parser (`sim_config.h`) reads a config file with sections
for model, dataset, simulation, validation, and debug. Precedence is:

```
CLI flag  >  JSON config  >  SimConfig default
```

So a single `sim_xgb.json` is the base, and `--max-samples 500` overrides one key
at runtime without editing the file. Empty paths are auto-derived from
`artifacts_dir` + `model_type` conventions (`xgb` → `xgb_model.onnx`).

---

## 5. The Contract Between Stages

The most subtle and important part of the system. Three artifacts must agree
exactly, or inference produces silent garbage.

### The normalisation layout problem

The Python pipeline normalises features **before** flattening the window. The
StandardScaler is fit on `X.reshape(-1, F)` — i.e. on the base `F=18` features.
But the ONNX model takes the flattened `216`-dim input.

This created a mismatch: `norm_features_mean.txt` had 18 values, but the C++
predictor needed to normalise 216 inputs. The fix: the exporter **tiles** the
norm params with `np.repeat(params, seq_len)`, producing 216 values in
feature-major order — matching the flatten layout exactly:

```
norm_mean[i]  applies to flat column i
where flat column i = base_feature (i // seq_len), timestep (i % seq_len)
```

Because every timestep of a given feature shares the same mean/std (the scaler
was fit per-base-feature), the tiling is correct: `[m0,m0,...×12, m1,m1,...]`.

### The three-way agreement

```
feature_names.txt        216 names  ─┐
norm_features_mean.txt   216 values ─┼─ must all equal seq_len × F
ONNX input dimension     216        ─┘
```

`norm_features_std.txt` must also be 216. The C++ side cross-checks all three
([V-TB-5](#6-validation-architecture)) and refuses to run on mismatch.

### Numerical equivalence

The payoff: the C++ simulation reproduces the Python metrics **exactly**.

```
Python training:  R²=0.9845  RMSE=755.36  MAE=535.87
C++ SystemC-AMS:  R²=0.9845  RMSE=755.36  MAE=535.87
```

This is the validation that the entire export → deploy chain is faithful.

---

## 6. Validation Architecture

The deployment side has **23 runtime checks** across four categories. They exist
because a deployed inference pipeline fails silently — a wrong normalisation
constant produces plausible-looking but wrong numbers. The checks turn silent
corruption into loud, located errors.

### NormParams checks (V1–V8) — `norm_params.h`

Run when loading normalisation files. All eight run (not just first-fail) so one
run surfaces every problem:

| Check | Catches |
|---|---|
| V1 | Files missing or unreadable |
| V2 | mean/std length mismatch |
| V3 | Feature count ≠ declared count |
| V4 | Zero std (division by zero at inference) |
| V5 | NaN/Inf in feature params |
| V6 | target_std ≤ 0 |
| V7 | NaN/Inf in target params |
| V8 | Negative std (nonsensical) |

### ONNX checks (V-ONNX-1/2/3) — `onnx_predictor.h`

| Check | When | Catches |
|---|---|---|
| V-ONNX-1 | After load | Model input dim ≠ feature count |
| V-ONNX-2 | At construction | Model not callable / non-finite output |
| V-ONNX-3 | Per prediction | Output outside `[target_min, target_max]` |

### Source/Sink checks (V-SRC, V-SINK)

| Check | Catches |
|---|---|
| V-SRC-1 | TDF tick count ≠ samples + 1 (scheduling bug) |
| V-SRC-2 | Sample feature count ≠ declared |
| V-SINK-1 | Predictions exceeding error threshold (counted) |
| V-SINK-2 | CSV open/write failures |

### Testbench checks (V-TB-1…8) — `testbench.h`

Orchestrate the above plus:

| Check | When | Catches |
|---|---|---|
| V-TB-4 | Pre-sim | First-**real**-sample dry-run produces sane prediction |
| V-TB-5 | Pre-sim | Three-way feature count agreement |
| V-TB-6 | Post-sim | R² < 0 (worse than mean baseline) |
| V-TB-7 | Post-sim | Out-of-range prediction count |
| V-TB-8 | Post-sim | Final tick-rate consistency |

The V-TB-4 dry-run is especially valuable: it runs inference on the actual first
row of the test set *before* the simulation starts, printing prediction vs ground
truth. If the normalisation contract is broken, you see it immediately rather than
after a full simulation run.

---

## 7. Extending the System

### Adding a new model (e.g. LightGBM)

**Training side** — three edits:

1. Create `model_lgbm.py` implementing `BaseModel`. For sklearn-style models,
   return a single-element history dict; copy `model_xgb.py` as a template.
2. Register in `main.py`:
   ```python
   MODEL_REGISTRY = { ..., "lgbm": {"pytorch": False} }
   ```
3. Add a branch in `_build_model()`:
   ```python
   if mtype == "lgbm":
       from model_lgbm import LGBMPowerModel
       return LGBMPowerModel.from_config(config, n_features)
   ```

Optionally add a branch in `exporter.py` `_model_section()` for a clean report
(the generic fallback handles it otherwise).

**Config side** — create `config_lgbm.json` with `"type": "lgbm"`.

**Deployment side** — *zero changes* if the model exports to ONNX with a
`[batch, n_features]` float input. The C++ side is fully model-agnostic; just
point `sim_lgbm.json` at the new `artifacts_dir`.

### Adding a new dataset

1. Write a preprocessing config (or reuse Stage 0 generically).
2. Write a training config with `target_column` and any `auto_cyclical` /
   `lag_target_steps`. Everything else auto-detects.
3. Write a `sim_<dataset>.json` pointing at the artifacts.

No code changes at any stage.

### Adding a new validation check

Add it to the appropriate header and tag it (`V-XXX-N`). The pattern: accumulate
errors into a list, report all at once, let the `Testbench` decide whether to
abort. Never throw on the inference hot path.

### Adding a new TDF module (e.g. a moving-average filter between estimator and sink)

Create the module header, instantiate it in `Testbench::run()`, and wire its
ports into the signal chain. The signal types (`double`, `bool`,
`mlsim::FeatureVector`) are already defined.

---

## 8. Known Weaknesses & Limitations

An honest assessment of where the system is fragile or could be improved.

### Architectural

- **XGBoost ONNX export is fragile.** `skl2onnx` has no XGBoost converter;
  `xgboost.save_model(".onnx")` writes XGBoost's *binary* format, not ONNX. The
  working path requires `onnxmltools`. The model also exports to `.json`/`.ubj`
  as a fallback, but those are not loadable by ONNX Runtime in C++. If
  `onnxmltools` is absent, deployment silently has no ONNX file.

- **The JSON parser is minimal.** `sim_config.h` hand-rolls a parser supporting
  only flat objects, strings, numbers, bools, and string arrays — one level of
  nesting. It tolerates `//` comments (non-standard). Any structural complexity
  beyond the documented schema will misparse. A real deployment should use
  nlohmann/json.

- **Normalisation tiling assumes feature-major flattening.** The exporter's
  `_tile_norm_params` and the pipeline's `_flatten_window` must stay in lockstep.
  If one changes the layout (e.g. to timestep-major), the other breaks silently.
  This coupling is documented but not enforced by a shared constant.

### Modelling

- **No multi-step forecasting.** The system predicts one step ahead (`horizon=1`).
  Multi-horizon would require either recursive prediction (error accumulation) or
  a model with multiple outputs (architecture change).

- **The lag features create feature explosion.** `seq_len=12 × F=18 = 216`
  features. At `seq_len=36` this becomes 648. Tree models handle this, but the
  ONNX graph and per-tick inference cost grow linearly.

- **Window warmup is not modelled in deployment.** The first `seq_len` samples in
  a real stream have no history. The training pipeline drops these rows; the C++
  side assumes the test CSV already contains valid windows. A true streaming
  deployment would need a warmup buffer.

### Deployment

- **Single-sample inference (batch size 1).** Each TDF tick runs one ONNX
  inference. This is correct for the one-sample-per-tick model but leaves
  throughput on the table. Batching would require buffering, which conflicts with
  the timed semantics.

- **The dry-run builds a second ORT session.** `V-TB-4` constructs a temporary
  `Ort::Session` just for the first-sample check, then `ONNXPredictor` builds
  another. Two model loads. Negligible for small models, wasteful for large ones.

- **No model versioning.** Nothing records which training run produced which
  artifacts. If `feature_names.txt` and `xgb_model.onnx` come from different runs,
  the feature-count checks may pass while the semantics are wrong.

- **Float32 inference, float64 training.** sklearn/XGBoost train in float64; ONNX
  Runtime infers in float32. The validation tolerates `|Δ| < 1e-3`, but for
  ill-conditioned models this could matter.

### Testing

- **No automated test suite.** Validation is runtime (in-simulation), not
  unit/integration tests. `RunningMetrics` and `ONNXPredictor` are SystemC-free
  by design specifically to *enable* unit testing, but no tests are written yet.

---

## 9. Results

XGBoost deployed in SystemC-AMS, full Tetuan test set (7855 samples):

```
Target             : zone1_power
TDF ticks total    : 7856   (7855 samples + 1 stop tick)
Mean ground truth  : 29054.29 W
Mean prediction    : 29388.39 W
Pred range         : [17720.16, 44260.58] W
---------------------------------------------------------
MAE                : 535.87 W
RMSE               : 755.36 W
R²                 : 0.9845
P95 abs error      : 1616.15 W
|err| > 2000 W     : 154 samples (2.0 %)
```

**Wall-clock:** 0.40 s total, 0.33 s elaboration, 0.07 s for 7856 inferences
(~9 µs/inference on CPU).

**The headline result:** the C++ SystemC-AMS metrics match the Python training
metrics to the decimal (R²=0.9845, RMSE=755.36, MAE=535.87). The export →
normalise → infer → denormalise chain is numerically faithful, validating the
entire deployment path.