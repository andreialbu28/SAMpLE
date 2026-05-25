# DataPipeline

**File:** `data_pipeline.py`

Dataset-agnostic data pipeline. Auto-detects timestamps and feature columns.
Minimal config is three keys; everything else has sensible defaults.

## Minimal config

```json
{
  "paths": { "dataset": "mydata.csv", "output_dir": "./output" },
  "data":  { "target_column": "zone1_power" },
  "model": { "type": "rf" }
}
```

Everything else auto-detects or uses defaults shown below.

## Auto-detection

| Thing | Strategy |
|-------|---------|
| Timestamp column | dtype → name heuristic → parse attempt |
| Feature columns | All numeric columns except target/timestamp/excludes |

## Optional enrichment (all opt-in)

| Config key | Effect |
|-----------|--------|
| `auto_cyclical` | List of `{accessor, period}` dicts → generates `<acc>_sin`, `<acc>_cos` |
| `add_is_weekend` | Adds `is_weekend = int(dayofweek >= 5)` |
| `lag_target_steps` | Adds `<target>_lagN` columns before windowing |
| `rf_flatten_window` | Flattens `[N, seq_len, F]` → `[N, seq_len×F]` (feature-major) |

## Key defaults

| Key | Default |
|-----|---------|
| `sequence_length` | 12 |
| `test_size` | 0.15 |
| `val_size` | 0.15 |
| `batch_size` | 256 |

## Lag feature insight

Power consumption is strongly autoregressive. Adding `lag_target_steps: [1,2,3,6,12,36]`
lifted RF R² from **0.49 → 0.97**. The dominant feature importances in the final
model are all `zone1_power_lagN` terms.

## Window flattening

When `rf_flatten_window=True`, each `[seq_len, F]` window is flattened to
`[seq_len × F]` in **feature-major order**:

```
feat0_lag(S-1), feat0_lag(S-2), ..., feat0_lag0,
feat1_lag(S-1), ...
```

For `seq_len=12, F=18` → 216 dimensions. The exporter tiles norm params to match
this layout exactly. See [Stage Contract](../reference/contract.md).

## Attributes after `build()`

| Attribute | Type | Description |
|-----------|------|-------------|
| `normalizer` | `Normalizer` | Fitted scaler (training split only) |
| `n_features` | `int` | Number of base feature columns |
| `feature_cols` | `list[str]` | Final resolved feature names |
| `flat_feature_names` | `list[str]` | Column names for flat arrays |
| `X_*_flat`, `y_*_flat` | `np.ndarray` | Flat arrays for sklearn models |

## Normalizer class

`Normalizer` wraps two `StandardScaler` instances (features + target). Key property:
the scaler is fit on `X_train.reshape(-1, F)` — i.e. on the base feature space,
not the flattened space. The exporter tiles the resulting 18 params to 216.

```python
normalizer.feature_mean      # shape [F]
normalizer.feature_std       # shape [F]
normalizer.target_mean       # float
normalizer.target_std        # float
normalizer.inverse_transform_y(y_scaled)   # denormalise predictions
```