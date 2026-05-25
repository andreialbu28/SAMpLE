# Stage 3 — SystemC-AMS Deployment

**Location:** `03_embed_into_SystemC_AMS/`

Runs the trained ONNX model inside a SystemC-AMS Timed Dataflow (TDF) simulation.
One TDF tick = one sample = one ONNX inference.

## Module topology

```mermaid
flowchart LR
    SRC["AMS_DataSource\n(streams test samples)"]
    EST["ML_Estimator_TDF\n(ONNX inference)"]
    SNK["Sink_TDF\n(CSV + metrics)"]

    SRC -->|"FeatureVector\n(216 doubles)"| EST
    SRC -->|"ground_truth\n(double)"| EST
    SRC -->|"valid (bool)"| EST
    EST -->|"prediction (double)"| SNK
    EST -->|"ground_truth (double)"| SNK
    EST -->|"abs_error (double)"| SNK
    EST -->|"ready (bool)"| SNK
```

All three modules are in a **single TDF cluster** with a 600 s period (10-min Tetuan
interval). There are no SystemC DE events crossing into the cluster.

## File layout

```
03_embed_into_SystemC_AMS/
├── include/
│   ├── feature_vector.h      Runtime-sized TDF payload
│   ├── norm_params.h         Norm file loader + 8 validation checks
│   ├── onnx_predictor.h      ONNX Runtime wrapper (SystemC-free)
│   ├── ams_data_source.h     TDF source module
│   ├── ml_estimator_tdf.h    TDF estimator module
│   ├── running_metrics.h     Online metric accumulator (SystemC-free)
│   ├── sink_tdf.h            TDF sink module
│   ├── sim_config.h          Zero-dependency JSON parser + SimConfig
│   ├── csv_loader.h          Header-only CSV reader
│   └── testbench.h           Wiring + pre/post-sim validation
├── src/
│   └── main.cpp              CLI parsing + config merge + Testbench launch
├── sim_xgb.json              XGBoost simulation config
├── sim_rf.json               RF simulation config
└── build.sh                  g++ build script (C++14, SystemC + ORT)
```

## Running

```bash
cd 03_embed_into_SystemC_AMS/
./build.sh
./build/ml_sim --config sim_xgb.json

# Override one key at runtime
./build/ml_sim --config sim_xgb.json --max-samples 500 --debug-verbose
```

## Results (XGBoost, full test set)

```
TDF ticks      : 7856   (7855 samples + 1 stop tick)
MAE            : 535.87 W
RMSE           : 755.36 W
R²             : 0.9845
P95 abs error  : 1616 W
Wall clock     : 0.07 s for 7856 inferences (~9 µs/sample)
```