# BaseModel Interface

**File:** `base_model.py`

Abstract base class that every model in the system implements. Six methods,
no exceptions.

## Interface

```python
class BaseModel(ABC):

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """[N, F] or [N, seq, F] → [N] in normalised target space."""

    @abstractmethod
    def fit(self, X_tr, y_tr, X_va, y_va) -> dict:
        """Train and return history dict."""

    @abstractmethod
    def save(self, path: str) -> None: ...

    @abstractmethod
    def load(self, path: str) -> None: ...

    @abstractmethod
    def summary(self) -> None:
        """Print architecture / hyperparameters."""

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict, n_features: int) -> "BaseModel": ...
```

## History dict schema

`fit()` must return a dict with this schema so that `Evaluator`, `Visualizer`,
and `Exporter` work with any model without knowing its type:

```python
{
    "train_loss":    [float, ...],   # one per epoch
    "val_loss":      [float, ...],
    "lr_history":    [float, ...],
    "best_epoch":    int,
    "best_val_loss": float,
}
```

Models with no epochs (RF, XGBoost) return single-element lists. This keeps
downstream code uniform — no model-specific branching in the evaluator.

## Adding a new model

1. Create `model_xxx.py` with a class implementing `BaseModel`.
2. Add `"xxx": {"pytorch": False}` to `MODEL_REGISTRY` in `main.py`.
3. Add a branch in `_build_model()` in `main.py`.
4. Optionally add a branch in `exporter.py._model_section()` for a clean report
   (the generic fallback handles it otherwise).