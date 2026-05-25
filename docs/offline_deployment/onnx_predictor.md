# onnx_predictor.h

**Namespace:** `mlsim`

Wraps ONNX Runtime for single-sample inference. Has **no SystemC dependency** — it
operates on `std::vector<double>` in and `double` out. This allows unit testing
without a SystemC simulation context.

## Construction

```cpp
ONNXPredictor predictor(
    onnx_path,          // path to .onnx file
    norm_params,        // loaded NormParams
    target_min,         // prediction range check lower bound (-inf = disabled)
    target_max          // prediction range check upper bound (+inf = disabled)
);
```

Construction runs V-ONNX-1 and V-ONNX-2 checks (see below). Throws
`std::runtime_error` on failure — caught and reported by `Testbench`.

## Inference

```cpp
double prediction = predictor.predict(feature_vector);
// Returns value in original (watt) scale.
// Normalises features, runs ORT session, denormalises output.
// Returns NaN if out-of-range check fires (V-ONNX-3).
```

The hot path (inside `predict()`) does not throw. Range violations increment
an internal counter accessed via `out_of_range_count()`.

## Validation checks

| Check | When | Condition |
|-------|------|-----------|
| V-ONNX-1 | At construction | ONNX input dim == declared `n_features` |
| V-ONNX-2 | At construction | Zero-vector dry-run produces finite output |
| V-ONNX-3 | Per prediction | Output within `[target_min, target_max]` |

## Float32 note

ONNX Runtime infers in float32. The predictor converts `double → float32` before
feeding the ORT session and `float32 → double` on the output. For well-conditioned
models the precision difference is negligible; see [Known Weaknesses](../reference/weaknesses.md).

## Internal normalisation

```
x_norm[i] = (x[i] - feature_mean[i]) / feature_std[i]
y_orig     = y_norm × target_std + target_mean
```

`feature_mean` and `feature_std` are the 216-element tiled arrays from
`norm_features_mean.txt` and `norm_features_std.txt`.