# Extending the System

## Adding a new model (e.g. LightGBM)

Three edits in Stage 1, zero in Stage 3.

### Stage 1 — training

**1. Create `model_lgbm.py`** implementing `BaseModel`:

```python
class LGBMPowerModel(BaseModel):

    @classmethod
    def from_config(cls, config: dict, n_features: int) -> "LGBMPowerModel":
        m = config["model"]
        model = LGBMPowerModel()
        model.lgbm = lgb.LGBMRegressor(
            n_estimators=m.get("n_estimators", 1000),
            learning_rate=m.get("learning_rate", 0.05),
            max_depth=m.get("max_depth", 6),
        )
        return model

    def fit(self, X_tr, y_tr, X_va, y_va) -> dict:
        self.lgbm.fit(X_tr, y_tr,
                      eval_set=[(X_va, y_va)],
                      callbacks=[lgb.early_stopping(50)])
        best_mse = float(self.lgbm.best_score_["valid_0"]["l2"])
        return {
            "train_loss": [best_mse], "val_loss": [best_mse],
            "lr_history": [0.05], "best_epoch": self.lgbm.best_iteration_,
            "best_val_loss": best_mse
        }
```

**2. Register in `main.py`:**

```python
MODEL_REGISTRY = {
    ...,
    "lgbm": {"pytorch": False},
}
```

**3. Add a branch in `_build_model()`:**

```python
if mtype == "lgbm":
    from model_lgbm import LGBMPowerModel
    return LGBMPowerModel.from_config(config, n_features)
```

Optionally add a branch in `exporter.py._model_section()` for a clean report.
The generic fallback handles it otherwise.

### Stage 3 — deployment

Zero changes. The C++ side is fully model-agnostic. Point `sim_lgbm.json` at
the new `artifacts_dir`. If the model exports to ONNX with `[batch, n_features]`
float32 input and `[batch, 1]` float32 output, it works.

---

## Adding a new dataset

1. Preprocess to a CSV with a timestamp column, numeric features, and a target column.
2. Write a training config with `target_column` and any `auto_cyclical` /
   `lag_target_steps`. Everything else auto-detects.
3. Write `sim_<dataset>.json` pointing at the new `artifacts_dir`.

No code changes at any stage.

---

## Adding a new validation check

```cpp
// In the appropriate header, inside the check-running method:
if (/* condition fails */) {
    errors.push_back("[V-XX-N] descriptive error message");
}
// At the end:
return errors.empty();
```

Tag it with the next sequential ID. For hot-path (per-tick) checks, increment
a counter instead of calling `errors.push_back`.

---

## Adding a new TDF module

1. Create `include/my_filter.h` inheriting from `sca_tdf::sca_module`.
2. Instantiate in `Testbench::run()`:
   ```cpp
   auto filter = std::make_unique<MyFilter>("filter");
   ```
3. Wire its ports into the existing signal chain.

The signal types (`double`, `bool`, `mlsim::FeatureVector`) are already defined.
No changes to other modules are needed.

---

## Changing the TDF period

The period is `SimConfig.period_sec` — set it in the JSON config or via
`--period` on the CLI. All three TDF modules use the same period.

For a real streaming deployment with a different sensor rate (e.g. 60 s instead
of 600 s), change `period_sec: 60` in the config and retrain with matching
`sequence_length` and `lag_target_steps`.