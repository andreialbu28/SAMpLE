# Online backend

`model.backend = "online"` — native C++ learners that are **trained during the
simulation**. At every tick the learner predicts from the current features and
its own history, then learns from the observed target. No Python, no ONNX
Runtime, no separate training phase.

Choose the learner with `model.type` and tune it with `model.params`:

| `type` | Learner | Cost / tick | `params` (defaults) |
|--------|---------|-------------|---------------------|
| `nlms_arx` | normalised-LMS ARX | O(d) | `na`=4, `mu`=0.5, `norm_warmup`=16 |
| `ewrls_arx` *(default)* | exponentially-weighted RLS ARX | O(d²) | `na`=4, `lambda`=0.999, `delta`=0.01, `norm_warmup`=16 |
| `hedge` | Hedge ensemble of persistence / daily / weekly / trend / hour-mean experts | O(K) | `eta`=1.0, `daily_lag`, `weekly_lag` (from `period_sec`), `hour_sin_feature`="hour_sin", `hour_cos_feature`="hour_cos" |
| `ghmm` | Gaussian-HMM regimes with per-regime ARX experts | O(S²+S·d) | `num_states`=3, `na`=3, `mu_step`=0.4, `norm_warmup`=24 |
| `ekf_mlp` | one-hidden-layer MLP trained by an extended Kalman filter | O(W²) | `hidden`=8, `P0`=1, `Rmeas`=1, `Qproc`=1e-5, `norm_warmup`=16, `seed`=7 |
| `krls_ald` | kernel RLS with approximate-linear-dependence sparsification | O(m²) | `gamma`=0.05, `nu`=0.1, `m_max`=60, `norm_warmup`=16 |
| `gbt` | online gradient-boosted regression stumps | O(T) | `num_stumps`=30, `shrinkage`=0.1, `leaf_lr`=0.05, `norm_warmup`=16, `seed`=12345 |
| `gp` | sliding-window exact Gaussian process | O(W³) amortised | `window`=100, `gamma`=0.05, `sigma_f`=1, `sigma_n`=0.1, `norm_warmup`=16 |

`d` is the number of features. `na` is the number of past targets used by ARX
models. `norm_warmup` is the number of ticks used to initialise the online
feature/target normalisers before the first prediction (`ready` stays false
until then). The `hedge` learner needs the hour-of-day encoding among the
features; the names are configurable.

```bash
sample_sim --config online.json --set model.type=gp --set model.params.window=200
sample_sim --list     # learners compiled into the binary
```

## Warm start

By default a learner starts from scratch when the simulation starts. With
`dataset.train_csv` it is first trained on those rows in `initialize()`
(predict-then-update, exactly as during the simulation, but without outputs or
metrics). `sample-ml split` produces such a file (`train_stream.csv`).

## Forecast horizon

`simulation.forecast.horizon_steps` keeps the simulation running after the last
row, without ground truth. Autoregressive learners (`nlms_arx`, `ewrls_arx`,
`hedge`, `ghmm`) are fed their own predictions; the others keep their
parameters frozen. The Hedge ensemble degenerates to a flat forecast in this mode
(see [Known limitations](../limitations.md)).

## Adding a learner

Implement `sample::online::ILearner` (`include/sample/online/learner.h`:
`push`, `ready`, `predict`, `update`, …) and register a factory:

```cpp
sample::online::LearnerRegistry::instance().add("my_learner",
    [](const sample::online::LearnerContext& c) {
        return std::unique_ptr<sample::online::ILearner>(
            new MyLearner(c.num_features(), c.params.get("alpha", 0.1)));
    });
```

It is then available as `"type": "my_learner"`. To bypass the online backend
altogether, implement `sample::IMLModel` directly (see [Extending](../extending.md)).
