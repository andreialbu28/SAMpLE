# Known limitations

- **One-step-ahead prediction.** `IMLModel::predict()` returns one value per
  tick; multi-horizon outputs are not modelled yet. The free-running forecast of
  `CsvSource` (autoregressive models fed with their own predictions) is the only
  multi-step mode.
- **Hedge ensemble in a free-running forecast.** In closed loop the Hedge
  learner receives its own prediction as target, so the persistence expert has
  zero loss, takes all the weight, and the forecast stays at the last observed
  value. Use an ARX learner (`ewrls_arx`, `nlms_arx`) or `ghmm` for long
  forecasts; scored one-step-ahead predictions are not affected.
- **Single-sample inference.** Each TDF activation runs one ONNX inference with
  batch size 1. This is semantically correct, but leaves throughput unused.
- **Normalisation layout coupling.** For flattened-window models the
  normalisation files are tiled per feature (`np.repeat(params, seq_len)`, the
  same feature-major order as the flattened window). The Python exporter and the
  windowing must stay in sync. Dimensions are checked at load time, the ordering
  cannot be.
- **Float32 inference.** ONNX Runtime runs in float32 while scikit-learn and
  XGBoost train in float64; differences are below 1e-3 for the bundled models.
- **No model versioning.** Nothing ties an artefact to the training run that
  produced it, beyond the files being in the same directory.
- **Same C++ standard as SystemC.** Code including `systemc.h` must be compiled
  with the standard SystemC was built with (see [C++ library](cpp-library.md)).
- **Linux.** The scripts and CMake find modules are written and tested for Linux
  x86-64.
