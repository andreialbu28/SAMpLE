# testbench.h

**Namespace:** `mlsim`

Owns all modules, signals, and wiring. The `run()` method performs pre-simulation
validation, launches `sc_start()`, and performs post-simulation checks.

## Ownership

```cpp
class Testbench {
    // Modules (unique_ptr for safe lifetime)
    std::unique_ptr<AMS_DataSource>    source_;
    std::unique_ptr<ML_Estimator_TDF>  estimator_;
    std::unique_ptr<Sink_TDF>          sink_;

    // TDF signals
    sca_tdf::sca_signal<FeatureVector> sig_features_;
    sca_tdf::sca_signal<double>        sig_ground_truth_;
    sca_tdf::sca_signal<bool>          sig_valid_;
    sca_tdf::sca_signal<double>        sig_prediction_;
    sca_tdf::sca_signal<double>        sig_abs_error_;
    sca_tdf::sca_signal<bool>          sig_ready_;
};
```

## Pre-simulation checks (V-TB-1..5)

Executed in `run()` before `sc_start()`.

| Check | What it verifies |
|-------|-----------------|
| V-TB-1 | `NormParams::load()` succeeds (runs V1–V8 internally) |
| V-TB-2 | CSV test set file is openable |
| V-TB-3 | ONNX model file is accessible |
| V-TB-4 | First-real-sample dry-run: loads sample 0, runs `ONNXPredictor::predict()`, checks the result is finite and within range |
| V-TB-5 | Three-way feature count agreement: `feature_names.txt` count == `norm_mean` line count == ONNX input dimension |

V-TB-4 is especially valuable: it prints prediction vs ground truth before the
simulation starts, so a misconfigured normalisation is visible immediately.

## Post-simulation checks (V-TB-6..8)

| Check | Condition |
|-------|-----------|
| V-TB-6 | R² ≥ 0 (negative R² means the model is worse than the mean baseline) |
| V-TB-7 | `out_of_range_count` from `ONNXPredictor` |
| V-TB-8 | `source.tick_count() == n_samples + 1` |

## Why `sc_main` is under 30 lines

`sc_main` only parses CLI, loads config, constructs `Testbench`, and calls `run()`.
All SystemC object lifetime is managed by `Testbench` — this is the only safe
approach since `sc_main` must remain in scope for the entire simulation.