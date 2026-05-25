# Models

Three models are implemented. All implement `BaseModel`.

---

## LSTMPowerModel

**File:** `model_lstm.py`

Bidirectional LSTM trained end-to-end with PyTorch. Expects `[N, seq_len, F]` input.

### Architecture

```
Input [N, seq_len, F]
  └─ BiLSTM layers (num_layers, hidden_size, dropout)
       └─ Last hidden state → Linear → [N, 1]
```

Key decisions:
- Bidirectional doubles effective hidden size for each layer.
- Dropout applied between layers (not on the final layer).
- `from_config()` reads `hidden_size`, `num_layers`, `dropout`, `bidirectional`.

### Training (handled by Trainer)

- Optimizer: `AdamW` with `weight_decay`
- LR schedule: `CosineAnnealingWarmRestarts` with linear warmup
- Gradient clipping: `clip_grad_norm_` at `grad_clip_norm`
- Early stopping: patience on validation MSE
- Checkpoint: best weights saved to `best_model.pt`

### ONNX export

`torch.onnx.export()` with `opset_version=12`. Input shape
`[batch, seq_len, n_features]`.

---

## RFPowerModel

**File:** `model_rf.py`

`sklearn.ensemble.RandomForestRegressor`. Expects flat `[N, seq_len×F]` input.

### Key config keys

| Key | Default | Description |
|-----|---------|-------------|
| `n_estimators` | 300 | Number of trees |
| `max_depth` | 15 | Maximum tree depth |
| `min_samples_leaf` | 2 | Minimum samples per leaf |
| `max_features` | `"sqrt"` | Features to consider per split |

### Training

One call to `model.fit(X_train_flat, y_train_flat)`. Returns a single-element
history dict. Validation MSE is computed by calling `model.predict(X_val_flat)`.

### ONNX export

Uses `skl2onnx.convert_sklearn()`. Input is a float32 `[N, 216]` array.
Output is float32 `[N, 1]` in normalised target space.

---

## XGBPowerModel

**File:** `model_xgb.py`

`xgboost.XGBRegressor`. Expects flat `[N, seq_len×F]` input.

### Key config keys

| Key | Default | Description |
|-----|---------|-------------|
| `n_estimators` | 1000 | Maximum boosting rounds |
| `max_depth` | 6 | Tree depth |
| `learning_rate` | 0.05 | Step size shrinkage |
| `early_stopping_rounds` | 50 | Patience on validation |

In practice, early stopping fires after ~125 trees.

### ONNX export

!!! warning "Fragile export path"
    `skl2onnx` has no XGBoost converter.
    `xgboost.save_model(".onnx")` writes XGBoost's binary format, not ONNX.

    The working path uses `onnxmltools.convert_xgboost()`. If `onnxmltools` is
    absent, the model is saved as `.json`/`.ubj` (not loadable by ONNX Runtime in C++).

    Verify the export: `python -c "import onnxruntime; onnxruntime.InferenceSession('xgb_model.onnx')"`.