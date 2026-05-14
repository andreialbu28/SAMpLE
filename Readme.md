# FDL2026 — SystemC-AMS ML Testbench

Power consumption forecasting via ONNX-exported ML models running inside a
SystemC-AMS TDF simulation. Supports Random Forest (RF) and bidirectional LSTM.

---

## Repository layout

```
FDL2026/
│
├── build.sh                    ← unified build (bash build.sh rf|lstm|all)
│
├── include/                    ← ALL shared C++ headers (no model-specific code)
│   ├── base_predictor.h        ← IPredictor abstract interface
│   ├── csv_loader.h            ← CSVLoader + TestSample (shared by both models)
│   ├── feature_vector.h        ← rfsim::FeatureVector  (RF TDF signal type)
│   ├── lstm_feature_vector.h   ← lstmsim::LSTMFeatureVector (LSTM TDF signal type)
│   ├── ams_data_source.h       ← AMS_DataSource TDF module (RF pipeline)
│   ├── lstm_data_source.h      ← LSTM_DataSource TDF module (LSTM pipeline)
│   ├── onnx_rf_predictor.h     ← ONNXRFPredictor : IPredictor
│   ├── onnx_lstm_predictor.h   ← ONNXLSTMPredictor : IPredictor
│   ├── rf_estimator_tdf.h      ← RF_Estimator_TDF  TDF module
│   └── lstm_estimator_tdf.h    ← LSTM_Estimator_TDF TDF module
│
├── models/
│   ├── rf/
│   │   ├── main.cpp            ← sc_main for the RF testbench
│   │   ├── train_rf.py         ← train + export RF to ONNX
│   │   └── rf_artifacts/       ← GENERATED (gitignore this)
│   │       ├── rf_model.onnx
│   │       ├── rf_norm_mean.txt
│   │       ├── rf_norm_std.txt
│   │       ├── rf_target_mean.txt
│   │       ├── rf_target_std.txt
│   │       └── test_set.csv
│   │
│   └── lstm/
│       ├── main.cpp            ← sc_main for the LSTM testbench
│       ├── train_real.py       ← train bidirectional LSTM (PyTorch)
│       ├── export_onnx.py      ← export model.pt → model.onnx
│       ├── export_test_set.py  ← produce lstm_artifacts/test_set.csv
│       ├── preprocess_data.py  ← produce cleaned_power_data.csv
│       └── lstm_artifacts/     ← GENERATED (gitignore this)
│           ├── model.onnx
│           ├── norm_mean.txt
│           ├── norm_std.txt
│           ├── target_norm.txt
│           └── test_set.csv
│
├── datasets/
│   └── Tetuan City power consumption.csv   ← raw dataset (gitignore if large)
│
└── build/                      ← GENERATED binaries (gitignore this)
    ├── rf_sim
    └── lstm_sim
```

---

## Prerequisites

| Dependency | Version tested | Notes |
|---|---|---|
| g++ | ≥ 9 | C++17 required (`-std=c++17`) |
| SystemC | 2.3.3 or 2.3.4 | `$SYSTEMC_HOME` |
| SystemC-AMS | 2.3.4 | `$SYSTEMC_AMS_HOME` (can equal `$SYSTEMC_HOME`) |
| ONNX Runtime | 1.20.0 | prebuilt `.tar.gz` from github.com/microsoft/onnxruntime/releases |
| Python | ≥ 3.9 | for training scripts |
| PyTorch | ≥ 2.0 | LSTM training |
| scikit-learn | ≥ 1.3 | RF training + scalers |
| skl2onnx | ≥ 1.16 | RF → ONNX export |
| onnxruntime (Python) | ≥ 1.17 | validation in Python |

---

## Step-by-step: Random Forest

### 1 — Train and export

```bash
cd FDL2026/
python models/rf/train_rf.py
```

This creates `models/rf/rf_artifacts/` with:
- `rf_model.onnx`
- `rf_norm_mean.txt`, `rf_norm_std.txt`
- `rf_target_mean.txt`, `rf_target_std.txt`
- `test_set.csv`

### 2 — Build

```bash
# from FDL2026/ root
bash build.sh rf
```

Override paths if needed:

```bash
SYSTEMC_HOME=/opt/systemc-2.3.4 \
ONNXRUNTIME_HOME=/opt/ort-1.20 \
bash build.sh rf
```

### 3 — Run

```bash
./build/rf_sim
```

All paths default to `models/rf/rf_artifacts/`. Override any of them:

```bash
./build/rf_sim \
  --csv   models/rf/rf_artifacts/test_set.csv \
  --onnx  models/rf/rf_artifacts/rf_model.onnx \
  --norm-mean models/rf/rf_artifacts/rf_norm_mean.txt \
  --norm-std  models/rf/rf_artifacts/rf_norm_std.txt \
  --target-mean-file models/rf/rf_artifacts/rf_target_mean.txt \
  --target-std-file  models/rf/rf_artifacts/rf_target_std.txt \
  --output rf_predictions.csv \
  --period 600 \
  --debug-every 500
```

---

## Step-by-step: LSTM

### 1 — Preprocess

```bash
cd FDL2026/
python models/lstm/preprocess_data.py
# → preprocessing_phase_output/cleaned_power_data.csv
```

### 2 — Train

```bash
python models/lstm/train_real.py
# → best_model.pt, norm_mean.txt, norm_std.txt, target_norm.txt
```

### 3 — Export to ONNX

```bash
# rename best_model.pt to model.pt first (export_onnx.py looks for model.pt)
cp best_model.pt model.pt
python models/lstm/export_onnx.py
# → model.onnx
```

### 4 — Build test set CSV + copy artifacts

```bash
python models/lstm/export_test_set.py
# → models/lstm/lstm_artifacts/test_set.csv
# → models/lstm/lstm_artifacts/model.onnx
# → models/lstm/lstm_artifacts/norm_mean.txt
# → models/lstm/lstm_artifacts/norm_std.txt
# → models/lstm/lstm_artifacts/target_norm.txt
```

### 5 — Build

```bash
bash build.sh lstm
```

### 6 — Run

```bash
./build/lstm_sim
```

Override paths:

```bash
./build/lstm_sim \
  --csv         models/lstm/lstm_artifacts/test_set.csv \
  --onnx        models/lstm/lstm_artifacts/model.onnx \
  --norm-mean   models/lstm/lstm_artifacts/norm_mean.txt \
  --norm-std    models/lstm/lstm_artifacts/norm_std.txt \
  --target-norm models/lstm/lstm_artifacts/target_norm.txt \
  --output lstm_predictions.csv \
  --period 600 \
  --debug-every 200
```

**Note:** the first 24 lines of `lstm_predictions.csv` will have `tick_type=warm-up`
because the LSTM needs 24 timesteps before it can produce a prediction.
The final MAE/RMSE/R² printed to stdout exclude those ticks.

---

## Build both at once

```bash
bash build.sh all
# produces build/rf_sim  and  build/lstm_sim
```

---

## Output CSV columns

Both simulators write the same columns:

| Column | Description |
|---|---|
| `t_sec` | Simulation time in seconds |
| `tdf_tick` | TDF tick counter (1-indexed) |
| `sample_idx` | Logged-sample counter (warm-up ticks excluded) |
| `predicted_W` | Model prediction in Watts |
| `actual_W` | Ground truth from test CSV |
| `abs_error_W` | `|predicted - actual|` |
| `tick_type` | `new`, `repeated`, `pre-data`/`warm-up`, `post-data` |

---

## Adding a new model

1. Create `include/onnx_<name>_predictor.h` implementing `IPredictor`
   (`push`, `ready`, `predict`, `last_prediction`, `num_features`, `backend_name`).
2. Add `include/<name>_feature_vector.h` if the feature set differs.
3. Create `models/<name>/main.cpp` (copy the RF or LSTM main as a template).
4. Add a `build_<name>()` function in `build.sh` and a `case` branch.
5. Write `models/<name>/train_<name>.py` and `export_test_set.py`.

The TDF modules (`AMS_DataSource`, `RF_Estimator_TDF`, `LSTM_Estimator_TDF`,
`Sink_TDF`) and `CSVLoader` do **not** need to change.