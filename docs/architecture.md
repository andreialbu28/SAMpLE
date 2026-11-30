# Architecture

SAMpLE turns a machine-learning model into an ordinary **SystemC-AMS Timed
Dataflow (TDF) module**. ML inference fits TDF naturally: at each activation a
fixed set of input features produces one deterministic output. So a trained
model can be a TDF processing block, with no co-simulation layer, no embedded
Python interpreter and no inter-process communication.

```
                 ┌──────────────────────────── sample::MLModule ──────────────────────────────┐
  features ─────▶│  sliding window ──▶ IMLModel::predict(window) ──────────────▶ prediction  │────▶ prediction
                 │   (required_window_size()        ▲                    ready ──────────────│────▶ ready
                 │    feature vectors)              │ created in initialize()               │
  ground_truth ─▶│  IMLModel::update(target)    IMLBackend ("online" | "onnx" | yours)       │────▶ valid
   (optional)    │  running metrics                                                          │   (optional)
                 └────────────────────────────────────────────────────────────────────────────┘
```

## The three abstractions

### `IMLModel` — what every model looks like to the simulation

`include/sample/core/ml_model.h`. The interface defined in the SAMpLE paper:

| Method | Meaning |
|--------|---------|
| `required_window_size()` | how many past feature vectors the model needs per prediction |
| `predict(window)` | maps the window (oldest first) to the prediction for the current tick |
| `update(target)` | incremental learning step with the ground truth of the current tick |
| `supports_training()` | whether `update()` adapts the model during the simulation |

plus four small extensions: `ready()` (the model's own warm-up is over),
`is_autoregressive()` (feed it its own prediction when no ground truth exists),
`num_features()` and `name()`.

Because the TDF module only talks to `IMLModel`, an ONNX-exported Random Forest
and a native online learner are **indistinguishable from the simulation's point
of view**. They can be compared on the same testbench, dataset split and
metric code. Their simulation cost (latency, memory) is also measured inside the
virtual platform, not in an isolated benchmark.

### `IMLBackend` — how a model is built

`include/sample/core/ml_backend.h`. A backend creates and validates an
`IMLModel` from the configuration. The module looks it up by name
(`model.backend`) in the `BackendRegistry`:

| Backend | Models | Training | Requires |
|---------|--------|----------|----------|
| `online` | 8 native C++ learners ([list](backends/online.md)) | during the simulation, one `update()` per tick | nothing beyond SystemC |
| `onnx` | anything exported to ONNX ([format](backends/onnx.md)) | outside SAMpLE, with any toolchain | ONNX Runtime |

The trade-off between ecosystem portability (ONNX) and per-tick adaptability
(native C++) is structural, which is why both backends exist side by side.

### `MLModule` — the TDF primitive

`include/sample/tdf/ml_module.h`. It follows the standard TDF lifecycle:

| Phase | What happens |
|-------|--------------|
| constructor | stores the configuration; creates the optional ports if requested |
| `set_attributes()` | sets the timestep from `simulation.period_sec` (when > 0; otherwise the cluster's timestep is used) |
| `initialize()` | builds the backend and the model, runs the backend's validity checks. On failure it prints the reason and calls `sc_stop()`. If `dataset.train_csv` is set, an online learner is first warmed up on it |
| `processing()` | slides the window, calls `predict()`, writes `prediction` and `ready`; with ground truth, calls `update()` **after** predicting, updates the metrics and writes `valid` |
| `end_of_simulation()` | prints samples, MAE, RMSE, R², P95 \|error\| |

Ports:

| Port | Type | Presence | Meaning |
|------|------|----------|---------|
| `features` | `sca_in<sample::FeatureVector>` | always | input feature vector of this tick |
| `prediction` | `sca_out<double>` | always | model output (0 until `ready`) |
| `ready` | `sca_out<bool>` | always | true once `required_window_size()` vectors have been seen and the model's warm-up is over |
| `ground_truth()` | `sca_in<double>` | `Ports::Evaluation` | observed target; enables online training and metrics. NaN = not available |
| `valid()` | `sca_out<bool>` | `Ports::Evaluation` | ready **and** within the acceptance criteria of `validation` (target range, maximum error) |

TDF ports cannot stay unbound, so the optional ports exist only when the module
is built with `MLModule::Ports::Evaluation` (the default). Use
`Ports::Inference` to deploy a model with only the three mandatory ports.

## Ordering guarantee

At every tick the model predicts `y(t)` **before** it receives `y(t)` through
`update()`. Every metric is therefore a strict one-step-ahead score; a model
can never fit the value it is evaluated on. The unit test
`tests/test_module.cpp` checks this.

When no ground truth is available (deployment, or the free-running forecast
horizon of `CsvSource`), training models are not updated. Autoregressive ones
are fed their own prediction (closed loop), so that their lag buffers keep moving.

## Building blocks around the primitive

| Header | Class | Role |
|--------|-------|------|
| `core/config.h` | `Config` | the [5-section JSON configuration](configuration.md) |
| `core/feature_vector.h` | `FeatureVector` | runtime-sized TDF payload |
| `core/metrics.h` | `RunningMetrics` | streaming MAE / RMSE / R² / P95 |
| `core/csv.h` | `CsvReader` | loads named columns of a CSV |
| `tdf/csv_source.h` | `CsvSource` | TDF source replaying a dataset (and an optional forecast horizon) |
| `tdf/csv_logger.h` | `CsvLogger` | TDF sink writing one CSV line per tick |
| `testbench.h` | `Testbench` | `CsvSource → MLModule → CsvLogger` from one config |

## Python side

The C++ library only needs a deployment artefact for the `onnx` backend. The
`sample_ml` package provides the rest of the workflow described in the paper
(see [Python package](python.md)):

1. **preprocessing**: a config-driven pipeline (load, clean, feature engineering
   with cyclical encodings, statistics) and a chronology-preserving split;
2. **offline training**: a reference workflow (ARX, Random Forest, XGBoost,
   LSTM) that writes ONNX artefacts;
3. **`write_artifact()`**: packages a model trained with *any* toolchain.
