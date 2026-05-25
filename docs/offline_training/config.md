# Training Config Reference

Config files in `01_offline_phase/train_model/Tetuan_Dataset/`.

## Full XGBoost config

```json
{
  "paths": {
    "dataset":    "/path/to/cleaned_power_data.csv",
    "output_dir": "./training_output_xgb"
  },
  "data": {
    "target_column":      "zone1_power",
    "exclude_columns":    ["day_of_week_sin", "day_of_week_cos"],
    "sequence_length":    12,
    "test_size":          0.15,
    "val_size":           0.15,
    "auto_cyclical": [
      {"accessor": "hour",      "period": 24},
      {"accessor": "dayofweek", "period": 7},
      {"accessor": "month",     "period": 12}
    ],
    "add_is_weekend":     true,
    "lag_target_steps":   [1, 2, 3, 6, 12, 36],
    "rf_flatten_window":  true
  },
  "model": {
    "type":                 "xgb",
    "n_estimators":         1000,
    "max_depth":            6,
    "learning_rate":        0.05,
    "subsample":            0.8,
    "colsample_bytree":     0.8,
    "early_stopping_rounds": 50
  },
  "training": {
    "batch_size": 256
  },
  "outputs": {
    "norm_features_mean":     "norm_features_mean.txt",
    "norm_features_std":      "norm_features_std.txt",
    "norm_target_params":     "norm_target_params.txt",
    "best_model_filename":    "xgb_model.onnx",
    "training_log_filename":  "training_log.csv",
    "report_filename":        "training_report.txt"
  }
}
```

## Key differences between model configs

| Key | RF config | XGB config | LSTM config |
|-----|-----------|------------|-------------|
| `lag_target_steps` | `[1,2,3,6,12,36]` | `[1,2,3,6,12,36]` | absent |
| `rf_flatten_window` | `true` | `true` | absent |
| `sequence_length` | 12 | 12 | 12 |
| `auto_cyclical` | yes | yes | yes |
| Model keys | RF-specific | XGB-specific | LSTM-specific |

The LSTM config omits `lag_target_steps` and `rf_flatten_window` so that its
`n_features` remains stable and saved weights stay compatible across re-runs.