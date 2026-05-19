# Random Forest ONNX Inference in SystemC-AMS

Standalone testbench that loads a Random Forest model (exported to ONNX) and runs it from inside a SystemC-AMS TDF 
module to predict Zone 1 power consumption on the Tetuan dataset.

## Project layout

```
rf_standalone/
├── README.md
├── CMakeLists.txt
├── build.sh                     # one-shot build helper (alternative to cmake)
├── train_rf.py                  # Python: train RF + export ONNX
├── include/
│   ├── onnx_rf_predictor.h      # ORT wrapper (load ONNX, run inference)
│   ├── csv_loader.h             # tiny CSV reader for the test set
│   └── rf_estimator_tdf.h       # SystemC-AMS TDF module hosting the RF
└── src/
    └── main.cpp                 # sc_main: wires data source -> RF TDF -> sink
```

## Pipeline at a glance

```
       +-------------------+        +-----------------------+        +------------+
CSV -> | DataSource_TDF    | ---->  | RF_Estimator_TDF      | ---->  | Sink_TDF   |
       | reads features    |  vec   | normalises, runs ONNX |  scalar| logs &     |
       | + ground truth    |        | denormalises output   |        | computes   |
       +-------------------+        +-----------------------+        | metrics    |
                                                                     +------------+
```

The TDF module is **completely model-agnostic at the data path level**:
it just calls `predict(features)` on every TDF tick. The model object
lives inside it, owned by `unique_ptr<ONNXRFPredictor>`.

## Build & run

```bash
# 1) Train and export the ONNX model
python train_rf.py
#    -> produces:  rf_artifacts/rf_model.onnx
#                  rf_artifacts/rf_norm_mean.txt   (feature scaler mean)
#                  rf_artifacts/rf_norm_std.txt    (feature scaler std)
#                  rf_artifacts/rf_target_mean.txt
#                  rf_artifacts/rf_target_std.txt
#                  rf_artifacts/test_set.csv       (features + ground truth)

# 2) Build the SystemC simulator
./build.sh                       # or: mkdir build && cd build && cmake .. && make

# 3) Run the simulation
./build/rf_sim --csv rf_artifacts/test_set.csv \
               --onnx rf_artifacts/rf_model.onnx \
               --norm-mean rf_artifacts/rf_norm_mean.txt \
               --norm-std  rf_artifacts/rf_norm_std.txt \
               --target-mean-file rf_artifacts/rf_target_mean.txt \
               --target-std-file  rf_artifacts/rf_target_std.txt \
               --period 600
```

`--period 600` = one TDF sample every 600 s, matching the 10-minute
sampling of the Tetuan dataset.

## Output

* `predictions.csv` — `t_sec, predicted_W, actual_W, abs_error_W`
* console summary  — MAE, RMSE, R² on the test set

## Required dependencies

* SystemC ≥ 2.3.3 (with SystemC-AMS 2.3)
* ONNX Runtime ≥ 1.15
* CMake ≥ 3.16 *or* the included `build.sh`
* Python: scikit-learn, skl2onnx, pandas, numpy, matplotlib (training only)
