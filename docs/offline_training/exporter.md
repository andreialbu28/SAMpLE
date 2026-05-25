# TrainingExporter

**File:** `exporter.py`

Persists all artifacts that Stage 3 (SystemC-AMS deployment) requires.

## Method signature

```python
exporter.export_all(
    normalizer,          # fitted Normalizer
    history,             # training history dict
    metrics,             # evaluation metrics dict
    config,              # full config dict
    X_test=None,         # flat test features (for test_set.csv)
    y_test=None,         # test targets (for test_set.csv)
)
```

## Files written

| File | Lines | Description |
|------|-------|-------------|
| `norm_features_mean.txt` | 216 | Tiled feature scaler means |
| `norm_features_std.txt` | 216 | Tiled feature scaler stds |
| `norm_target_params.txt` | 2 | `[target_mean, target_std]` |
| `feature_names.txt` | 216 | Flat column names (one per line) |
| `test_set.csv` | 7856 | Denormalised test set with header |
| `training_log.csv` | n_epochs | `epoch, train_loss, val_loss, lr` |
| `training_report.txt` | — | Human-readable run summary |

## Norm param tiling

The `StandardScaler` is fit on base features `[N×seq_len, F=18]`. But the
ONNX model takes flat `[N, 216]` input. The exporter tiles with:

```python
tiled = np.repeat(params, seq_len)  # [F] → [F × seq_len], feature-major
```

`norm_features_mean.txt` and `norm_features_std.txt` have 216 entries.
The C++ predictor applies `mean[i]` and `std[i]` directly to flat column `i`.

## Report model-awareness

`_model_section()` and `_training_section()` are separate methods with branches
per model type. A generic fallback dumps all non-private config keys for future
model types.

!!! note "Adding a model"
    Only `_model_section()` and `_training_section()` need new branches.
    Everything else is generic.