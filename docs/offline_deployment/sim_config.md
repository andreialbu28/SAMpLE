# sim_config.h

Zero-dependency JSON parser and `SimConfig` struct.

## Why a custom parser?

The deployment binary cannot depend on nlohmann/json or any other external library
beyond SystemC and ONNX Runtime. A hand-rolled parser for a fixed, shallow schema
is the most portable solution.

## Supported JSON subset

- Flat objects (one level of nesting supported)
- String values, number values (int or float), booleans, string arrays
- `//` line comments (non-standard)

!!! warning "Limitation"
    Arbitrary nested objects are not supported. Any structural complexity beyond the
    documented schema will silently misparse. See [Known Weaknesses](../reference/weaknesses.md).

## SimConfig struct

```cpp
struct SimConfig {
    // [model]
    std::string model_type      = "rf";
    std::string artifacts_dir   = "";
    std::string onnx_path       = "";
    std::string norm_mean_path  = "";
    std::string norm_std_path   = "";
    std::string norm_target_path = "";

    // [dataset]
    std::string csv_path        = "";
    std::string target_col      = "zone1_power";
    std::string feature_names_file = "";
    std::vector<std::string> feature_names = {};

    // [simulation]
    double      period_sec      = 600.0;
    int         max_samples     = -1;      // -1 = all
    std::string output_csv      = "predictions.csv";

    // [validation]
    double      error_threshold = 0.0;    // 0 = disabled
    double      target_min      = -inf;   // -inf = disabled
    double      target_max      = +inf;   // +inf = disabled

    // [debug]
    int         debug_every     = 500;
    bool        debug_verbose   = false;
};
```

## Path derivation

`derive_paths()` fills empty paths from `artifacts_dir + model_type`:

```
rf  → rf_model.onnx
xgb → xgb_model.onnx
lstm → lstm_model.onnx
```

## CLI override precedence

```
CLI flag  >  JSON config  >  SimConfig default
```

All sentinel values use `NaN` for doubles and `INT_MIN` for ints (no `std::optional` —
must be C++14 compatible with the SystemC ABI).

## Config file reference

```json
{
  "model_type":          "xgb",
  "artifacts_dir":       "/path/to/training_output_xgb",
  "csv_path":            "/path/to/training_output_xgb/test_set.csv",
  "target_col":          "zone1_power",
  "feature_names_file":  "/path/to/training_output_xgb/feature_names.txt",
  "period_sec":          600.0,
  "max_samples":         -1,
  "output_csv":          "predictions_xgb.csv",
  "error_threshold":     2000.0,
  "target_min":          10000.0,
  "target_max":          60000.0,
  "debug_every":         500,
  "debug_verbose":       false
}
```