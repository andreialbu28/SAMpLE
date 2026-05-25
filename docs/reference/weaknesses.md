# Known Weaknesses & Limitations

An honest assessment of where the system is fragile or could be improved.

---

## Architectural

### XGBoost ONNX export is fragile

`skl2onnx` has no XGBoost converter. `xgboost.save_model(".onnx")` writes
XGBoost's binary format, not ONNX. The working path requires `onnxmltools`:

```python
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
onnx_model = convert_xgboost(
    xgb_model, initial_types=[("float_input", FloatTensorType([None, n_features]))]
)
```

If `onnxmltools` is absent, the model saves as `.json`/`.ubj` (not loadable by
ONNX Runtime in C++). Verify after training:

```bash
python -c "import onnxruntime; onnxruntime.InferenceSession('xgb_model.onnx')"
```

### Minimal JSON parser

`sim_config.h` hand-rolls a parser supporting only flat objects, strings, numbers,
booleans, and string arrays — one level of nesting. Non-standard `//` comments work.
Any structural complexity beyond the documented schema will silently misparse.

A real deployment should use nlohmann/json (header-only, no extra build step).

### Normalisation tiling coupling

`exporter.py._tile_norm_params()` and `DataPipeline._flatten_window()` must stay
in lockstep: same feature-major order, same `seq_len`. If one changes the layout
without the other, all 23 validation checks still pass (dimensions agree) but
predictions are wrong. This coupling is documented but not enforced by a shared
constant.

---

## Modelling

### No multi-step forecasting

The system predicts one step ahead (`horizon=1`). Multi-horizon requires either
recursive prediction (error accumulation) or a model with multiple outputs
(architecture change in `BaseModel.predict()` and the ONNX export).

### Feature explosion

`seq_len=12 × F=18 = 216` features. At `seq_len=36`: 648. Tree models handle this,
but the ONNX graph and per-tick inference cost grow linearly with dimensionality.

### Window warmup not modelled

The first `seq_len` samples in a real stream have no history. The training pipeline
drops these rows. The C++ side assumes the test CSV already contains valid windows.
A true streaming deployment needs a warmup buffer of `seq_len` samples before
inference can start.

---

## Deployment

### Single-sample inference (batch size 1)

Each TDF tick runs one ONNX inference call. This is semantically correct for the
one-sample-per-tick model, but leaves throughput on the table. Batching across
multiple ticks would require buffering, which conflicts with the synchronous TDF
semantics.

### Two ORT sessions during pre-simulation

`V-TB-4` constructs a temporary `Ort::Session` just for the first-sample dry-run,
then `ONNXPredictor` constructs another in `before_simulation()`. Two model loads.
Negligible for small models; wasteful for large ones.

### No model versioning

Nothing records which training run produced which artifacts. If `feature_names.txt`
and `xgb_model.onnx` come from different training runs, the feature-count checks
may pass while the semantics are wrong.

### Float32 vs float64

sklearn/XGBoost train in float64. ONNX Runtime infers in float32. The predictor
converts `double → float32 → double`. For well-conditioned models the precision
difference is negligible (`|Δ| < 1e-3`), but for ill-conditioned models it could matter.

---

## Testing

### No automated test suite

Validation is runtime (in-simulation), not unit/integration tests.
`RunningMetrics` and `ONNXPredictor` are SystemC-free by design specifically to
**enable** unit testing, but no tests are currently written.

Recommended first tests:
- `RunningMetrics`: feed known values, check R²/MAE/RMSE against numpy.
- `ONNXPredictor`: load real model, predict on sample 0, compare to Python.
- `NormParams::load()`: feed malformed files, verify each of V1–V8 fires.