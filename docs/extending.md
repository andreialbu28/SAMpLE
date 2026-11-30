# Extending SAMpLE

| You want to… | Implement | Register |
|--------------|-----------|----------|
| run a model trained elsewhere | nothing: export it to ONNX | `sample_ml.write_artifact()` ([ONNX backend](backends/onnx.md)) |
| add an online learner | `sample::online::ILearner` | `sample::online::LearnerRegistry::instance().add(...)` ([online backend](backends/online.md)) |
| plug in a model of your own (any C++ code) | `sample::IMLModel` | pass it to the `MLModule` constructor, or wrap it in a backend |
| add a whole backend (another runtime, a co-simulated model, …) | `sample::IMLBackend` | `sample::BackendRegistry::instance().add(...)` |
| add a model to the Python training workflow | `sample_ml.training.base_model.BaseModel` | `sample_ml.training.register_model()` |

## A custom `IMLModel`

```cpp
class MovingAverage : public sample::IMLModel
{
public:
    std::size_t required_window_size() const override { return 6; }   // last hour of 10-min samples
    std::size_t num_features() const override { return 1; }
    std::string name() const override { return "moving-average"; }

    double predict(const sample::Window& w) override
    {
        double s = 0;
        for (const sample::FeatureVector& fv : w) s += fv[0];
        return s / w.size();
    }
};

sample::MLModule ml("ml", cfg, std::unique_ptr<sample::IMLModel>(new MovingAverage));
```

Override `supports_training()` and `update()` for a model that learns, `ready()`
for an internal warm-up and `is_autoregressive()` if it consumes past targets.

## A custom backend

```cpp
class MyBackend : public sample::IMLBackend
{
public:
    std::unique_ptr<sample::IMLModel> create(const sample::Config& cfg,
                                             const std::vector<std::string>& features) override
    {
        // read whatever you need from cfg.model.params, validate, throw on error
        return std::unique_ptr<sample::IMLModel>(new MyModel(cfg.model.params, features.size()));
    }
    std::string name() const override { return "mine"; }
};

// before sc_start():
sample::BackendRegistry::instance().add("mine", [] {
    return std::unique_ptr<sample::IMLBackend>(new MyBackend);
});
```

Any config with `"backend": "mine"` now uses it, including `sample_sim` if you
register the backend in your own copy of `tools/sample_sim.cpp`.

## Your own TDF modules around the primitive

`sample::MLModule` is a plain `sca_tdf::sca_module`: connect it to any TDF
signal of type `sample::FeatureVector` / `double` / `bool`, in any cluster.
`examples/custom_testbench/` shows a sensor model producing features and a power
manager consuming the predictions.
