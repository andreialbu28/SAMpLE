# SAMpLE — SystemC-AMS Machine LEarning framework

SAMpLE is a **header-only C++ library** that runs machine-learning models as
**SystemC-AMS Timed Dataflow (TDF) modules**. An ML estimator (a power model, a
sensor surrogate, a workload predictor, …) then executes inside your virtual
prototype, in lockstep with the rest of the platform. There is no
co-simulation layer, no embedded Python interpreter and no hand-translation of
the model to C++.

```cpp
#include <sample/sample.h>

sample::MLModule power_model("power_model", sample::Config::load("power_model.json"));
power_model.features(sensor_features);      // sca_tdf::sca_signal<sample::FeatureVector>
power_model.prediction(predicted_power);    // sca_tdf::sca_signal<double>
power_model.ready(prediction_ready);        // sca_tdf::sca_signal<bool>
```

What `power_model.json` selects is invisible to the rest of the design:

```json
{ "model": { "backend": "onnx",   "artifacts_dir": "models/xgb" } }       // trained in Python, run by ONNX Runtime
{ "model": { "backend": "online", "type": "ewrls_arx" } }                 // trained during the simulation, in C++
```

- [Concepts](#concepts)
- [Installation](#installation)
- [Using the library](#using-the-library)
- [The two backends](#the-two-backends)
- [Python package](#python-package)
- [Examples and case studies](#examples-and-case-studies)
- [Documentation](#documentation) · [Citation](#citation) · [License](#license)

## Concepts

SAMpLE follows the methodology of the paper (see [Citation](#citation)):

```
                 ┌──────────────────────────── sample::MLModule ──────────────────────────────┐
  features ─────▶│  sliding window ──▶ IMLModel::predict(window) ──────────────▶ prediction  │────▶ prediction
                 │                                  ▲                     ready ─────────────│────▶ ready
                 │                                  │ built in initialize() by              │
  ground_truth ─▶│  IMLModel::update(target)    IMLBackend  "online" | "onnx" | yours       │────▶ valid
   (optional)    │  running MAE / RMSE / R²                                                  │   (optional)
                 └────────────────────────────────────────────────────────────────────────────┘
```

| Abstraction | Header | Role |
|-------------|--------|------|
| `sample::IMLModel` | `core/ml_model.h` | the one interface every model implements: `required_window_size()`, `predict(window)`, `update(target)`, `supports_training()` |
| `sample::IMLBackend` | `core/ml_backend.h` | builds and validates an `IMLModel` from the configuration (`online`, `onnx`, or your own) |
| `sample::MLModule` | `tdf/ml_module.h` | the TDF primitive: standard lifecycle, mandatory ports `features` / `prediction` / `ready`, optional `ground_truth` / `valid` |
| `sample::Config` | `core/config.h` | JSON configuration with five sections: `model`, `dataset`, `simulation`, `validation`, `debug` |

Because the simulation only talks to `IMLModel`, an ONNX-exported Random Forest
and a native online learner are interchangeable. You can compare them on the
same testbench, data and metrics. At every tick the model predicts **before** it
receives the ground truth, so every reported metric is a strict one-step-ahead
score.

## Installation

Requirements: Linux x86-64, `g++` with C++14, CMake ≥ 3.16, `curl`, Python ≥ 3.10
(only for the Python package).

```bash
git clone https://github.com/andreialbu28/SAMpLE.git && cd SAMpLE

# SystemC 2.3.3, SystemC-AMS 2.3.4, ONNX Runtime 1.20 → deps/
# (skip it and export SYSTEMC_HOME / SYSTEMC_AMS_HOME / ONNXRUNTIME_HOME if you have them)
bash scripts/install_deps.sh

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
(cd build && ctest)                                # unit tests
cmake --install build --prefix /opt/sample      # optional: headers + CMake package
```

This builds the reference testbench `build/sample_sim`, the example
`build/examples/custom_testbench/custom_testbench` and the unit tests. Without
ONNX Runtime the library is configured without the `onnx` backend.

## Using the library

**In your CMake project:**

```cmake
add_subdirectory(SAMpLE)                 # or FetchContent, or find_package(SAMpLE) after install
target_link_libraries(my_platform PRIVATE SAMpLE::sample_onnx)   # SAMpLE::sample = online backend only
```

> SystemC encodes the C++ standard in its ABI: compile your platform with the
> same `-std` as your SystemC build (C++14 for `scripts/install_deps.sh`).

**Embedding a model** — `examples/custom_testbench/main.cpp` is a complete,
runnable design: a sensor model produces features, `sample::MLModule` learns the
power online, and a power manager consumes the prediction. In short:

```cpp
sample::MLModule ml("ml", cfg);                 // Ports::Evaluation: also ground_truth() and valid()
ml.features(features);
ml.ground_truth()(measured_power);              // optional: online training + metrics
ml.prediction(predicted_power);
ml.ready(ready);
ml.valid()(valid);                              // optional: acceptance criteria met
```

Pass `sample::MLModule::Ports::Inference` for a pure deployment with only the
three mandatory ports, or hand the module your own
`std::unique_ptr<sample::IMLModel>`.

**Evaluating a model on a dataset** — `sample_sim` replays a CSV through
`CsvSource → MLModule → CsvLogger`, prints the metrics and writes one CSV line
per tick:

```bash
./build/sample_sim --config sim.json
./build/sample_sim --config sim.json --set model.type=hedge --set model.params.eta=0.8
./build/sample_sim --list
```

## The two backends

| | `onnx` | `online` |
|---|---|---|
| Models | anything exported to ONNX: tabular `[batch, F]` or sequence `[batch, W, F]` inputs | NLMS-ARX, EW-RLS-ARX, Hedge ensemble, GHMM regimes, EKF-MLP, KRLS-ALD, online GBT, sliding-window GP |
| Training | outside SAMpLE, with any toolchain | inside the simulation, one `update()` per tick (optional warm start) |
| Artefact | directory with the `.onnx`, normalisation files, feature names | none: `model.type` + `model.params` |
| Load checks | normalisation files (V1–V8), input width (V-ONNX-1), dry run (V-ONNX-2) | feature list |
| Needs | ONNX Runtime | only SystemC / SystemC-AMS |

Details: [docs/backends/onnx.md](docs/backends/onnx.md),
[docs/backends/online.md](docs/backends/online.md).

## Python package

`sample_ml` covers what happens outside the simulation:

```bash
pip install -e ".[train]"          # `pip install -e .` without the training dependencies
```

| | |
|---|---|
| `sample-ml preprocess --config …` | config-driven cleaning and feature engineering (cyclical encodings, …) |
| `sample-ml split --config …` | chronological train / test split |
| `sample-ml train --config …` | reference training of ARX, RF, XGBoost or LSTM → ready-to-simulate ONNX artefact |
| `sample_ml.write_artifact(...)` | packages **any** ONNX model (scikit-learn, PyTorch, TensorFlow, …) for the `onnx` backend |

```python
from sample_ml import write_artifact
write_artifact("models/my_model", "my_model.onnx", feature_names=["temp", "hour_sin", "hour_cos"],
               feature_mean=scaler.mean_, feature_std=scaler.scale_, target_col="power", period_sec=600)
```
```bash
./build/sample_sim --config models/my_model/sim_config.json
```

## Examples and case studies

| Folder | |
|--------|---|
| [`examples/custom_testbench`](examples/custom_testbench) | `MLModule` inside a user-defined SystemC-AMS design, no data needed |
| [`examples/tetuan_power`](examples/tetuan_power) | case study 1 of the paper: power consumption of Tetouan city (52 416 samples, 10 min) |
| [`examples/uci_appliances`](examples/uci_appliances) | case study 2 of the paper: appliance energy of a low-energy house (19 735 samples, 10 min) |

Each case study runs the full methodology with one command: download,
preprocess, train four offline models and simulate them through ONNX, then
simulate the eight online learners, and print a results table.

```bash
bash examples/tetuan_power/run.sh
```

## Documentation

`docs/` is an MkDocs site: architecture, C++ API, configuration reference,
backends, Python package, extending, known limitations.

```bash
pip install -e ".[docs]" && mkdocs serve
```

## Citation

If you use SAMpLE in your research, please cite:

```bibtex
@article{albu2026sample,
  title   = {{SAMpLE}: A {SystemC-AMS} Machine LEarning-based Framework for Virtual Prototyping},
  author  = {Albu, Andrei Mihai and Vinco, Sara},
  year    = {2026},
  note    = {TODO: arXiv identifier}
}
```

This work received funding from the European Chips Joint Undertaking under
Framework Partnership Agreement No. 101139789 (HAL4SDV).

## License

[MIT](LICENSE). The datasets downloaded by the examples keep their original
CC BY 4.0 licence (see [examples/README.md](examples/README.md)).
