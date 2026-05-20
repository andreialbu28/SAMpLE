"""
base_model.py
-------------
Abstract base class that every model in this pipeline must implement.

Why this exists
───────────────
Trainer, Evaluator, Visualizer, and Exporter were written for the LSTM
and interact with it through:
  1. A predict(X) call that returns numpy predictions
  2. A summary() call for logging
  3. save() / load() for checkpointing

When a non-PyTorch model (e.g. Random Forest, XGBoost, ARX) is added,
those four downstream stages should NOT need to change.  They all talk
to a BaseModel, not to LSTMPowerModel or RFPowerModel directly.

Contract
────────
Every subclass must implement:
  predict(X: np.ndarray) -> np.ndarray
      X shape  : [N, n_features]  (NOT sequenced — flat feature matrix)
      Output   : [N]              (predictions in NORMALISED space)

  fit(X_train, y_train, X_val, y_val) -> dict
      Trains the model and returns a history dict with at least:
        { "best_val_loss": float, "best_epoch": int or None }

  save(path: str)  — persist the model to disk
  load(path: str)  — restore from disk

  summary()        — print a human-readable architecture/param summary

  from_config(config, n_features) -> BaseModel   [classmethod]

Note on sequences:
  The LSTM needs [N, seq_len, F] inputs internally.  It handles the
  reshaping inside its own predict() — from the outside, every model
  receives a flat [N, F] matrix and returns [N] predictions.
  DataPipeline stores the flat test arrays alongside the DataLoaders
  so both the LSTM (which uses the loader) and sklearn models (which
  use the flat array) can be evaluated through the same Evaluator.
"""

from abc import ABC, abstractmethod
import numpy as np


class BaseModel(ABC):

    # ------------------------------------------------------------------
    # Required interface
    # ------------------------------------------------------------------

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        X : [N, n_features]  normalised
        Returns [N] predictions in normalised space.
        """

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   np.ndarray, y_val:   np.ndarray,
    ) -> dict:
        """Train the model.  Returns a history dict."""

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist the model to disk."""

    @abstractmethod
    def load(self, path: str) -> None:
        """Restore the model from disk."""

    @abstractmethod
    def summary(self) -> None:
        """Print architecture / parameter summary."""

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict, n_features: int) -> "BaseModel":
        """Construct the model from the pipeline config dict."""