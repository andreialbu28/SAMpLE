# The Stage Contract

The most subtle and critical part of the system. Three artifact files must agree
exactly, or inference produces silent garbage — predictions that look plausible
but are wrong.

## The normalisation layout problem

The Python pipeline normalises features **before** flattening the window. The
`StandardScaler` is fit on `X_train.reshape(-1, F)` — on the base `F=18` features.
But the ONNX model takes the flattened `[N, 216]` input.

This creates a mismatch: `norm_features_mean.txt` would have 18 values, but the
C++ predictor needs to normalise 216 inputs. The fix: the exporter **tiles**
the norm params with:

```python
tiled = np.repeat(params, seq_len)   # [F=18] → [F×seq_len=216], feature-major
```

Because every timestep of a given feature shares the same mean/std (the scaler was
fit per-base-feature), the tiling is correct:

```
norm_mean[i]  applies to flat column i
flat column i = base feature (i // seq_len), timestep (i % seq_len)
```

So `norm_features_mean.txt` line `k` = `base_feature_mean[k // 12]`.

## The three-way agreement

```
feature_names.txt        216 names  ─┐
norm_features_mean.txt   216 values ─┼─ must all equal seq_len × F
ONNX input dimension     216        ─┘

norm_features_std.txt    216 values    must also match
```

`Testbench::V-TB-5` cross-checks all three before the simulation starts.

## Feature-major layout

Both `_flatten_window()` in Python and the tiling in `_tile_norm_params()` use
**feature-major order**:

```
feat0_lag11, feat0_lag10, ..., feat0_lag0,   (12 values for feature 0)
feat1_lag11, ..., feat1_lag0,                (12 values for feature 1)
...
feat17_lag11, ..., feat17_lag0               (12 values for feature 17)
```

lag0 = most recent timestep, lag11 = oldest. This matches
`X.transpose(0, 2, 1).reshape(N, F*S)` in Python.

## Why this coupling is dangerous

If someone changes `_flatten_window()` to timestep-major order but forgets to
change `_tile_norm_params()`, all 23 C++ validation checks will pass (the dimensions
still agree), but the predictor will apply the wrong mean/std to each input and
produce wrong predictions — silently.

The only protection is documentation of this coupling and a validation script
that compares Python-predicted vs C++-predicted values on the same sample.

## Numerical equivalence validation

Run the Python evaluator and the C++ simulator on the same test set and compare:

```
Python training:  R²=0.9845  RMSE=755.36  MAE=535.87
C++ SystemC-AMS:  R²=0.9845  RMSE=755.36  MAE=535.87
```

Identical to the decimal. This is the end-to-end validation that the contract holds.