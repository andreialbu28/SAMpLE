# Evaluator

**File:** `evaluator.py`

Model-agnostic evaluation. Two code paths: DataLoader (LSTM) and flat arrays
(RF/XGBoost).

## Methods

```python
evaluator.evaluate(test_loader)              # PyTorch path
evaluator.evaluate_flat(X_test, y_test)      # sklearn path
```

Both paths denormalise predictions with `normalizer.inverse_transform_y()` before
computing metrics.

## Metrics computed

| Metric | Formula | Notes |
|--------|---------|-------|
| **RMSE** | `√(mean((ŷ-y)²))` | In original watt scale |
| **MAE** | `mean(|ŷ-y|)` | In original watt scale |
| **MAPE** | `mean(|ŷ-y|/|y|) × 100` | Percentage; clips zero-target rows |
| **R²** | `1 - SS_res/SS_tot` | 1.0 = perfect, 0.0 = mean baseline |

## Attributes after evaluate()

```python
evaluator.y_true   # np.ndarray, original scale
evaluator.y_pred   # np.ndarray, original scale
```

Used by `TrainingVisualizer.plot_predictions()`.