# running_metrics.h

**Namespace:** `mlsim`

Online metric accumulator. **No SystemC dependency** — computable standalone
or in a unit test.

## Motivation

Running R² and RMSE correctly online (without storing all predictions) requires
numerically stable algorithms. A naive sum of squares accumulates catastrophic
cancellation for large values. This class uses Welford's online algorithm.

## Welford's algorithm (R² and variance)

```
On each update(y_true, y_pred):
    n++
    delta  = y_true - mean_true
    mean_true += delta / n
    delta2 = y_true - mean_true
    M2_true += delta * delta2           // online variance of y_true
    SS_res  += (y_true - y_pred)²
    // R² = 1 - SS_res / M2_true
```

This avoids subtracting two large sums, which would lose precision for
power values in the 10,000–60,000 W range.

## Metrics exposed

| Method | Description |
|--------|-------------|
| `r2()` | Coefficient of determination |
| `mae()` | Mean absolute error (watts) |
| `rmse()` | Root mean squared error (watts) |
| `p95_abs_error()` | 95th percentile of `|error|` (requires storing errors) |
| `n_samples()` | Samples processed |
| `out_of_threshold_count()` | Predictions where `|error| > threshold` |

## V-SINK-1

After simulation, `Testbench` reads `out_of_threshold_count()` and prints the
count and percentage. This is a warning, not a failure — the simulation still
reports full metrics even with many out-of-threshold predictions.