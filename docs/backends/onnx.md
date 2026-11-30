# ONNX backend

`model.backend = "onnx"` — models trained **outside** SAMpLE, with any toolchain
that exports ONNX (scikit-learn, XGBoost, LightGBM, PyTorch, TensorFlow, …), are
executed by ONNX Runtime inside the TDF module. You don't reimplement the model
in C++. Requires the `SAMpLE::sample_onnx` target.

## Deployment artefact

A directory, pointed to by `model.artifacts_dir`:

| File | Content |
|------|---------|
| `*.onnx` | the graph (`model.onnx_path` if the directory holds several) |
| `norm_features_mean.txt` | mean of each input feature, one per line |
| `norm_features_std.txt` | standard deviation of each input feature |
| `norm_target_params.txt` | target mean and standard deviation (2 lines) |
| `feature_names.txt` | input columns in order (use it as `dataset.feature_names_file`) |
| `sim_config.json` | optional ready-to-run config (written by `sample_ml`) |

Before each inference every feature vector is standardised with
`(x − mean) / std`, and the output is mapped back with `y · std + mean`.
A model trained on raw values uses mean 0 and std 1.

## Accepted graphs

| Input shape | Typical models | `required_window_size()` |
|-------------|----------------|--------------------------|
| `[batch, F]` | linear / ARX, tree ensembles, MLPs on flattened windows | 1 |
| `[batch, W, F]` | LSTM, GRU, TCN, transformers | `W` (or `model.window_size` if `W` is dynamic) |

The first output is read as one float per batch item. For sequence models the
TDF module keeps the last `W` feature vectors and passes them oldest-first:
`ready` becomes true at the `W`-th tick.

## Load-time checks

Run in `initialize()`; a failure stops the simulation with a precise message:

| Check | What it verifies |
|-------|------------------|
| V1–V8 | the three normalisation files exist, have consistent lengths matching the feature count, and contain finite values with std > 0 |
| V-ONNX-1 | the feature width of the ONNX input equals the configured feature count |
| V-ONNX-2 | a dry run on a zero-padded input returns a finite value |

## Packaging any model

```python
from sample_ml import write_artifact

# e.g. a scikit-learn pipeline exported with skl2onnx, trained on raw features
write_artifact("artefacts/my_model",
               onnx_model="my_model.onnx",           # path or onnx.ModelProto
               feature_names=["temp", "hour_sin", "hour_cos"],
               feature_mean=scaler.mean_, feature_std=scaler.scale_,   # or omit: identity
               target_mean=y_mean, target_std=y_std,                    # or omit: identity
               target_col="power", test_csv="test.csv", period_sec=600)
```

```bash
sample_sim --config artefacts/my_model/sim_config.json
```

`sample_ml.training` uses the same function for its four reference models.
