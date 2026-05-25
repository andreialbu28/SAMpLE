# Stage 1 — Model Training

**Location:** `01_offline_phase/train_model/Tetuan_Dataset/`

A model-agnostic training pipeline. Model selection is driven entirely by
`config["model"]["type"]`. The same `DataPipeline`, `Evaluator`, `Visualizer`,
and `Exporter` serve every model type.

## Component diagram

```mermaid
flowchart TD
    CFG[config_xgb.json] --> MAIN[main.py]
    MAIN --> DP[DataPipeline]
    DP --> REGISTRY{MODEL_REGISTRY}
    REGISTRY -->|pytorch=True| PT[_run_pytorch
LSTM + Trainer]
    REGISTRY -->|pytorch=False| SK[_run_sklearn
RF / XGBoost]
    PT --> EVAL[Evaluator]
    SK --> EVAL
    EVAL --> VIZ[TrainingVisualizer]
    VIZ --> EXP[TrainingExporter]
    EXP -->|artifacts| STAGE3["Stage 3
Deployment"]
```

## Artifacts produced

```
training_output_xgb/
├── xgb_model.onnx              ONNX inference graph (float input)
├── norm_features_mean.txt      216 scaler means (tiled, feature-major)
├── norm_features_std.txt       216 scaler stds  (tiled, feature-major)
├── norm_target_params.txt      [target_mean, target_std]
├── feature_names.txt           216 ordered column names
├── test_set.csv                Denormalised held-out set (7855 rows)
├── training_log.csv            Per-epoch loss / LR history
└── training_report.txt         Human-readable training summary
```

## Running

```bash
cd 01_offline_phase/train_model/Tetuan_Dataset/

# Random Forest
python main.py --config config_random_forest.json

# XGBoost
python main.py --config config_xgb.json

# LSTM
python main.py --config config_lstm.json
```

## Model comparison

| Model | seq_len | Flat dim | R² | RMSE (W) | MAPE |
|-------|---------|----------|-----|----------|------|
| RF (no lags) | 1 | 12 | 0.49 | 4307 | 13.8% |
| RF (lags) | 12 | 216 | 0.97 | 984 | 2.37% |
| XGBoost (lags) | 12 | 216 | **0.98** | **755** | **1.78%** |