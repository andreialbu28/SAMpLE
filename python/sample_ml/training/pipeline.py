"""
pipeline.py — reference offline training: cleaned CSV → trained model → ONNX artefact.

The model is chosen by config["model"]["type"] among the registered models
(arx, rf, xgb, lstm). The output directory becomes a SAMpLE deployment
artefact (see sample_ml.artifact) that the C++ "onnx" backend loads:

    sample_sim --config <output_dir>/sim_config.json

Usage:
    from sample_ml.training import train
    metrics = train("configs/training/rf.json")
or
    sample-ml train --config configs/training/rf.json
"""

import importlib
import os
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

from ..config import load_config
from .data_pipeline import DataPipeline
from .evaluator import Evaluator
from .exporter import TrainingExporter
from .visualizer import TrainingVisualizer

SEP = "=" * 70

# type → (module, class, trained with PyTorch DataLoaders?)
MODEL_REGISTRY: dict = {
    "arx":  ("sample_ml.training.models.arx",  "ARXPowerModel",  False),
    "rf":   ("sample_ml.training.models.rf",   "RFPowerModel",   False),
    "xgb":  ("sample_ml.training.models.xgb",  "XGBPowerModel",  False),
    "lstm": ("sample_ml.training.models.lstm", "LSTMPowerModel", True),
}


def register_model(name: str, model_class, pytorch: bool = False) -> None:
    """
    Make a custom model available as config["model"]["type"] == name.
    `model_class` implements sample_ml.training.base_model.BaseModel and a
    `from_config(config, n_features)` classmethod.
    """
    MODEL_REGISTRY[name] = (model_class, None, pytorch)


def _model_class(mtype: str):
    if mtype not in MODEL_REGISTRY:
        raise ValueError(f"unknown model type '{mtype}' (registered: {', '.join(MODEL_REGISTRY)})")
    target, cls_name, _ = MODEL_REGISTRY[mtype]
    return getattr(importlib.import_module(target), cls_name) if cls_name else target


def _banner(title: str) -> None:
    print(f"\n{SEP}\n  {title}\n{SEP}")


def _seed_everything(seed: int) -> None:
    """Make training repeatable: Python, NumPy and PyTorch RNGs."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def _select_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(config) -> dict:
    """Train, evaluate and export one model. Returns the test metrics."""
    warnings.filterwarnings("ignore")
    t0 = time.time()
    if not isinstance(config, dict):
        config = load_config(config)
    mtype = config.get("model", {}).get("type", "").lower()
    model_cls = _model_class(mtype)
    is_pytorch = MODEL_REGISTRY[mtype][2]
    os.makedirs(config["paths"]["output_dir"], exist_ok=True)
    _seed_everything(int(config.get("data", {}).get("random_seed", 42)))

    _banner(f"TRAINING [{mtype.upper()}]  |  {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"[Config] Dataset : {config['paths']['dataset']}")
    print(f"[Config] Output  : {config['paths']['output_dir']}")

    _banner("1 — Data pipeline")
    pipeline = DataPipeline(config)
    loaders = pipeline.build()

    if is_pytorch:
        history, metrics = _run_pytorch(config, pipeline, loaders, model_cls)
    else:
        history, metrics = _run_flat(config, pipeline, model_cls)

    _banner("DONE")
    print(f"  {mtype.upper()}  test RMSE {metrics['rmse']:.4f}   R² {metrics['r2']:.4f}"
          f"   ({time.time() - t0:.1f} s)\n"
          f"  artefact → {config['paths']['output_dir']}\n"
          f"  simulate → sample_sim --config {os.path.join(config['paths']['output_dir'], 'sim_config.json')}")
    return metrics


def _run_pytorch(config, pipeline, loaders, model_cls):
    import torch
    from .trainer import Trainer

    device = _select_device()
    train_loader, val_loader, test_loader = loaders
    out_dir = config["paths"]["output_dir"]

    _banner("2 — Model")
    model = model_cls.from_config(config, pipeline.n_features).to(device)
    model.summary()

    _banner("3 — Training")
    history = Trainer(model, config, device).fit(train_loader, val_loader)

    _banner("4 — Evaluation (best weights)")
    best_path = os.path.join(out_dir, config["outputs"]["best_model_filename"])
    model.load_state_dict(torch.load(best_path, map_location=device))
    evaluator = Evaluator(model, pipeline.normalizer, config, device)
    metrics = evaluator.evaluate(test_loader)

    _banner("5 — ONNX export")
    model.export_onnx(n_features_actual=pipeline.n_features)
    _save_sequence_test_set(config, pipeline)

    _banner("6 — Plots and artefact")
    viz = TrainingVisualizer(config)
    viz.plot_loss_curve(history)
    viz.plot_predictions(evaluator.y_true, evaluator.y_pred)
    config["data"]["feature_columns"] = pipeline.feature_cols
    TrainingExporter(config).export_all(pipeline.normalizer, history, metrics, config)
    return history, metrics


def _save_sequence_test_set(config, pipeline) -> None:
    """
    test_set.csv for sequence models: one row per time step. The seq_len-1 rows
    that precede the first test window are prepended, so that the sliding
    window kept by sample::MLModule equals the Python test windows exactly
    (those rows only fill the window; they are not scored).
    """
    seq = config["data"].get("sequence_length", 12)
    norm = pipeline.normalizer
    X = np.vstack([pipeline.X_val_flat[len(pipeline.X_val_flat) - (seq - 1):], pipeline.X_test_flat]) \
        if seq > 1 else pipeline.X_test_flat
    y = np.concatenate([pipeline.y_val_flat[len(pipeline.y_val_flat) - (seq - 1):], pipeline.y_test_flat]) \
        if seq > 1 else pipeline.y_test_flat
    df = pd.DataFrame(X * norm.feature_std + norm.feature_mean, columns=pipeline.feature_cols)
    df[config["data"]["target_column"]] = norm.inverse_transform_y(y)
    path = os.path.join(config["paths"]["output_dir"], "test_set.csv")
    df.to_csv(path, index=False)
    print(f"[Export] test set ({len(pipeline.X_test_flat):,} scored rows + {seq - 1} warm-up rows) → {path}")


def _run_flat(config, pipeline, model_cls):
    mtype = config["model"]["type"].upper()
    flat_n = pipeline.X_train_flat.shape[1]

    _banner("2 — Model")
    model = model_cls.from_config(config, flat_n)
    if hasattr(model, "feature_names") and not model.feature_names:
        model.feature_names = pipeline.flat_feature_names
    model.summary()

    _banner("3 — Training")
    history = model.fit(pipeline.X_train_flat, pipeline.y_train_flat,
                        pipeline.X_val_flat, pipeline.y_val_flat)

    _banner("4 — Evaluation")
    evaluator = Evaluator(model, pipeline.normalizer, config)
    metrics = evaluator.evaluate_flat(pipeline.X_test_flat, pipeline.y_test_flat)

    _banner("5 — ONNX export")
    if hasattr(model, "export_onnx"):
        model.export_onnx(n_features_actual=flat_n)
    else:
        print(f"[{mtype}] no export_onnx() — the model cannot run in SystemC-AMS")

    _banner("6 — Plots and artefact")
    TrainingVisualizer(config).plot_predictions(evaluator.y_true, evaluator.y_pred)
    model.save(os.path.join(config["paths"]["output_dir"], config["outputs"]["best_model_filename"]))
    config["data"]["feature_columns"] = pipeline.flat_feature_names
    TrainingExporter(config).export_all(pipeline.normalizer, history, metrics, config,
                                        X_test=pipeline.X_test_flat, y_test=pipeline.y_test_flat)
    return history, metrics
