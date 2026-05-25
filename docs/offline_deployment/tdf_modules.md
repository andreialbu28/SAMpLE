# TDF Modules

Three TDF modules in a single cluster.

---

## AMS_DataSource

**File:** `ams_data_source.h`

Streams test samples from the loaded CSV onto TDF signals tick-by-tick.

### Ports

| Port | Direction | Type | Description |
|------|-----------|------|-------------|
| `features_out` | `sca_out` | `FeatureVector` | 216-element feature vector |
| `ground_truth_out` | `sca_out` | `double` | Target value (denormalised) |
| `valid_out` | `sca_out` | `bool` | `true` for valid samples, `false` on last tick |

### Behaviour

- Tick 0: outputs first sample, sets `valid=true`.
- Tick 1..N-1: streams samples 1..N-1.
- Tick N: sets `valid=false`, calls `sc_stop()`.

The extra final tick (N+1 total for N samples) is why `V-TB-8` checks
`tick_count == n_samples + 1`.

### Validation checks

| Check | Fires when |
|-------|-----------|
| V-SRC-1 | `tick_count != n_samples + 1` (post-sim) |
| V-SRC-2 | Sample feature count ≠ declared `n_features` (per tick) |

---

## ML_Estimator_TDF

**File:** `ml_estimator_tdf.h`

TDF processing module. Owns one `ONNXPredictor` instance. On each valid tick,
normalises the input, runs ORT inference, and emits the prediction.

### Ports

Accepts all outputs from `AMS_DataSource`. Emits:

| Port | Type | Description |
|------|------|-------------|
| `prediction_out` | `double` | Denormalised prediction (watts) |
| `ground_truth_out` | `double` | Pass-through from source |
| `abs_error_out` | `double` | `|prediction - ground_truth|` |
| `ready_out` | `bool` | Mirrors `valid` from source |

### Design

Owns a `std::vector<double> scratch_` sized `n_features` at construction —
avoids per-tick allocation. The `ONNXPredictor` is constructed once in
`before_simulation()`.

---

## Sink_TDF

**File:** `sink_tdf.h`

TDF sink module. Logs predictions to CSV and delegates metric accumulation
to `RunningMetrics`.

### Behaviour

- Opens output CSV in `before_simulation()` (check V-SINK-2).
- Each tick: writes `sample_idx, prediction, ground_truth, abs_error` to CSV.
- Every `debug_every` samples: prints running metrics to stdout.
- Post-sim: triggers V-SINK-1 (out-of-range count).

### Debug output format

```
[Metrics|sample   500  t= 299400.0 s]  pred=35030.1  truth=34498.5  err=531.6  MAE=565.6  R²=0.9835
```