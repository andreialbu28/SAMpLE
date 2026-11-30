# SAMpLE

**SystemC-AMS Machine LEarning framework** — a header-only C++ library that
runs machine-learning models as SystemC-AMS Timed Dataflow (TDF) modules, so an
ML estimator executes inside a virtual prototype in lockstep with the rest of
the platform.

- **One TDF primitive**, `sample::MLModule`, with ports `features` →
  `prediction`, `ready`, plus optional `ground_truth` / `valid` for online
  evaluation.
- **One model interface**, `sample::IMLModel`
  (`required_window_size`, `predict(window)`, `update(target)`,
  `supports_training`), so every model family looks the same to the simulation.
- **Two interchangeable backends**: `onnx` runs models trained with any ML
  toolchain through ONNX Runtime; `online` provides eight native C++ learners
  that train during the simulation.
- **A JSON configuration** with five sections (model, dataset, simulation,
  validation, debug), the single source of truth for an experiment.
- **A Python companion package**, `sample_ml`, for preprocessing, reference
  training and packaging ONNX models as deployment artefacts.

| Start here | |
|---|---|
| [Getting started](getting-started.md) | install, build, first simulation |
| [Architecture](architecture.md) | how the pieces fit, TDF lifecycle, ordering guarantee |
| [C++ library](cpp-library.md) | CMake integration, embedding `MLModule` in your platform |
| [Configuration](configuration.md) | every key of the JSON config |
| [Online backend](backends/online.md) · [ONNX backend](backends/onnx.md) | the two backends |
| [Python package](python.md) | preprocessing, training, artefacts |
| [Examples](examples.md) | the two case studies of the paper |
| [Extending](extending.md) | custom models, learners, backends |
