# Using the C++ library

SAMpLE is **header-only**: `#include <sample/sample.h>` and link SystemC,
SystemC-AMS and, for the ONNX backend, ONNX Runtime.

## Adding SAMpLE to your project

=== "add_subdirectory / FetchContent"

    ```cmake
    # either a copy / git submodule of the repository ...
    add_subdirectory(third_party/SAMpLE)
    # ... or
    include(FetchContent)
    FetchContent_Declare(SAMpLE GIT_REPOSITORY https://github.com/andreialbu28/SAMpLE.git GIT_TAG main)
    FetchContent_MakeAvailable(SAMpLE)

    add_executable(my_platform main.cpp)
    target_link_libraries(my_platform PRIVATE SAMpLE::sample_onnx)   # or SAMpLE::sample
    ```

=== "installed package"

    ```bash
    cmake -S SAMpLE -B build && cmake --install build --prefix /opt/sample
    ```
    ```cmake
    find_package(SAMpLE REQUIRED)            # CMAKE_PREFIX_PATH=/opt/sample
    target_link_libraries(my_platform PRIVATE SAMpLE::sample_onnx)
    ```

=== "plain compiler"

    ```bash
    g++ -std=c++14 -DSAMPLE_WITH_ONNX \
        -I SAMpLE/include -I $SYSTEMC_HOME/include -I $SYSTEMC_AMS_HOME/include -I $ONNXRUNTIME_HOME/include \
        main.cpp -L ... -lsystemc-ams -lsystemc -lonnxruntime -lpthread
    ```

| Target | Contents | Extra dependency |
|--------|----------|------------------|
| `SAMpLE::sample` | core + `online` backend + TDF modules | — |
| `SAMpLE::sample_onnx` | the above + `onnx` backend (defines `SAMPLE_WITH_ONNX`) | ONNX Runtime |

CMake options: `SAMPLE_WITH_ONNX` (default ON), `SAMPLE_BUILD_TOOLS`,
`SAMPLE_BUILD_EXAMPLES`, `SAMPLE_BUILD_TESTS` (ON only when SAMpLE is the
top-level project). Dependencies are found through `SYSTEMC_HOME`,
`SYSTEMC_AMS_HOME`, `ONNXRUNTIME_HOME` (CMake or environment variables), then
`<SAMpLE>/deps/`, `/usr/local/systemc[-ams]`, `/opt/...`.

!!! warning "Use the C++ standard SystemC was built with"
    SystemC encodes the language standard in its ABI (`sc_api_version_..._cxx201402L`).
    SAMpLE's own targets default to C++14, matching `scripts/install_deps.sh`.
    In your project, compile with the same `-std` as your SystemC build,
    otherwise linking fails with an undefined `sc_api_version_*` symbol.

## Embedding a model in your platform

```cpp
#include <sample/sample.h>

int sc_main(int, char*[])
{
    sample::Config cfg = sample::Config::load("power_model.json");

    MySensors       sensors("sensors");                        // writes a sample::FeatureVector
    sample::MLModule ml("power_model", cfg);                   // Ports::Evaluation by default
    MyPowerManager  pm("pm");

    sca_tdf::sca_signal<sample::FeatureVector> features;
    sca_tdf::sca_signal<double> measured, predicted;
    sca_tdf::sca_signal<bool>   ready, valid;

    sensors.features(features);   sensors.power(measured);
    ml.features(features);
    ml.ground_truth()(measured);  // optional port: online training + metrics
    ml.prediction(predicted);
    ml.ready(ready);
    ml.valid()(valid);            // optional port
    pm.power(predicted);          pm.enable(ready);

    sc_core::sc_start(7 * 24 * 3600.0, sc_core::SC_SEC);
    sc_core::sc_stop();
    return ml.failed() ? 1 : 0;
}
```

`examples/custom_testbench/` is a complete, runnable version of this pattern.

- The feature vector must contain the features in the order of
  `dataset.feature_names` (or of `feature_names.txt` for an ONNX artefact).
- Without `simulation.period_sec` the module takes the timestep of its cluster.
- Pure deployment: `sample::MLModule ml("ml", cfg, sample::MLModule::Ports::Inference)`.
- A model built in code (no backend):
  `sample::MLModule ml("ml", cfg, std::unique_ptr<sample::IMLModel>(new MyModel))`.
- After the simulation: `ml.metrics().rmse()`, `ml.model()->name()`, `ml.rejected()`.

## Evaluating a model on a dataset

For the common case "replay a CSV and score the model", `sample::Testbench`
wires `CsvSource → MLModule → CsvLogger` from a single config:

```cpp
int sc_main(int argc, char* argv[])
{
    sample::Testbench tb(sample::Config::load(argv[1]));
    return tb.run();
}
```

This is exactly what the `sample_sim` tool does, with extra command-line options:

```bash
sample_sim --config sim.json
sample_sim --config sim.json --set model.type=hedge --set model.params.eta=0.8
sample_sim --list            # backends and online learners
```

`--set section.key=value` overrides any key of the [configuration](configuration.md).
The value is parsed as JSON when possible, otherwise taken as a string.

## Header map

```
include/sample/
├── sample.h                  umbrella header
├── testbench.h               reference testbench
├── core/                     no SystemC dependency
│   ├── ml_model.h            IMLModel, Window
│   ├── ml_backend.h          IMLBackend, BackendRegistry
│   ├── config.h  json.h      configuration
│   ├── feature_vector.h  metrics.h  csv.h
├── online/                   "online" backend: online_backend.h + 8 learners
├── onnx/                     "onnx" backend (only with SAMPLE_WITH_ONNX)
└── tdf/                      MLModule, CsvSource, CsvLogger
```
