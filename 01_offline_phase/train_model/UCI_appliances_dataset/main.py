"""
main.py
-------
Entrypoint for the power consumption forecasting pipeline.

Model selection is driven entirely by config["model"]["type"]:
    "lstm"  →  model_lstm.LSTMPowerModel   (PyTorch, uses Trainer + DataLoaders)
    "rf"    →  model_rf.RFPowerModel       (sklearn, flat arrays)
    "xgb"   →  model_xgb.XGBPowerModel    (future — add model_xgb.py + branch)

Adding a new model:
    1. Create model_xxx.py implementing BaseModel
    2. Add a branch in _build_model() below
    3. If it needs PyTorch training, set MODEL_REGISTRY["xxx"]["pytorch"] = True
    4. That's it — Evaluator, Visualizer, Exporter need no changes

Usage:
    python main.py                                    # uses config.json
    python main.py --config config_random_forest.json
"""

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime

import torch

from data_pipeline import DataPipeline
from evaluator     import Evaluator
from visualizer    import TrainingVisualizer
from exporter      import TrainingExporter

warnings.filterwarnings("ignore")
SEP = "=" * 70


# ─────────────────────────────────────────────────────────────────────────────
# Model registry
# ─────────────────────────────────────────────────────────────────────────────
# Each entry declares whether the model uses PyTorch (True) or sklearn (False).
# This drives which evaluation path and which training function is called.
# Adding a new model: add its type key here + implement _build_model() branch.

MODEL_REGISTRY: dict[str, dict] = {
    "lstm": {"pytorch": True},
    "rf":   {"pytorch": False},
    "xgb":  {"pytorch": False},
    "arx":  {"pytorch": False},
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    if not os.path.exists(path):
        print(f"[ERROR] Config not found: {path}")
        sys.exit(1)
    with open(path) as f:
        cfg = json.load(f)
    mtype = cfg.get("model", {}).get("type", "lstm")
    print(f"[Config] Loaded   : {path}")
    print(f"[Config] Dataset  : {cfg['paths']['dataset']}")
    print(f"[Config] Output   : {cfg['paths']['output_dir']}")
    print(f"[Config] Model    : {mtype.upper()}")
    return cfg


def select_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] GPU → {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[Device] Apple MPS")
    else:
        device = torch.device("cpu")
        print("[Device] CPU")
    return device


def banner(title: str) -> None:
    print(f"\n{SEP}\n  {title}\n{SEP}")


def _build_model(config: dict, n_features: int):
    """
    Instantiate the correct model class based on config["model"]["type"].
    For sklearn/flat models, n_features is the number of FLAT input columns
    (seq_len * F when rf_flatten_window=True, else F).
    """
    mtype = config.get("model", {}).get("type", "lstm").lower()

    if mtype == "lstm":
        from model_lstm import LSTMPowerModel
        # LSTM always uses the original n_features from DataPipeline
        # (i.e. number of columns in the sequence, NOT the flat dim)
        return LSTMPowerModel.from_config(config, n_features)

    if mtype == "rf":
        from model_rf import RFPowerModel
        return RFPowerModel.from_config(config, n_features)

    # ── Future models: add branches here ─────────────────────────────
    if mtype == "xgb":
        from model_xgb import XGBPowerModel
        return XGBPowerModel.from_config(config, n_features)

    if mtype == "arx":
        from model_arx import ARXPowerModel
        return ARXPowerModel.from_config(config, n_features)

    raise ValueError(
        f"Unknown model type '{mtype}'. "
        f"Registered types: {list(MODEL_REGISTRY)}. "
        f"Add model_{mtype}.py implementing BaseModel and a branch in _build_model()."
    )


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch training path  (LSTM and any future nn.Module model)
# ─────────────────────────────────────────────────────────────────────────────

def _run_pytorch(config: dict, pipeline: DataPipeline, loaders, device: torch.device):
    from trainer import Trainer

    train_loader, val_loader, test_loader = loaders

    banner(f"STAGE 2 — Model  [{config['model']['type'].upper()}]")
    model = _build_model(config, pipeline.n_features)
    model.to(device)
    model.summary()

    banner("STAGE 3 — Training")
    trainer = Trainer(model, config, device)
    history = trainer.fit(train_loader, val_loader)

    banner("STAGE 4 — Evaluation")
    best_path = os.path.join(
        config["paths"]["output_dir"],
        config["outputs"]["best_model_filename"]
    )

    banner("STAGE 4b — ONNX Export")
    # Save test set CSV for C++ testbench (LSTM path)
    import pandas as pd
    X_test_raw = (pipeline.X_test_flat * pipeline.normalizer.feature_std
                + pipeline.normalizer.feature_mean)
    y_test_raw = pipeline.normalizer.inverse_transform_y(pipeline.y_test_flat)
    df_test_out = pd.DataFrame(X_test_raw, columns=pipeline.feature_cols)
    df_test_out[config["data"]["target_column"]] = y_test_raw
    test_csv = os.path.join(config["paths"]["output_dir"], "test_set.csv")
    df_test_out.to_csv(test_csv, index=False)
    print(f"[LSTM] Test set saved ({len(df_test_out):,} rows) → {test_csv}")

    if hasattr(model, "export_onnx"):
        model.export_onnx(n_features_actual=pipeline.n_features)

    model.load_state_dict(torch.load(best_path, map_location=device))
    print(f"[Evaluation] Best weights loaded from {best_path}")
    evaluator = Evaluator(model, pipeline.normalizer, config, device)
    metrics   = evaluator.evaluate(test_loader)

    banner("STAGE 5 — Visualisation")
    viz = TrainingVisualizer(config)
    viz.plot_loss_curve(history)
    viz.plot_predictions(evaluator.y_true, evaluator.y_pred)

    banner("STAGE 6 — Export")
    # Inject base feature names for LSTM (no flattening)
    config["data"]["feature_columns"] = pipeline.feature_cols
    exporter  = TrainingExporter(config)
    out_paths = exporter.export_all(pipeline.normalizer, history, metrics, config)

    return history, metrics, out_paths


# ─────────────────────────────────────────────────────────────────────────────
# Sklearn / flat training path  (RF and any future sklearn model)
# ─────────────────────────────────────────────────────────────────────────────

def _run_sklearn(config: dict, pipeline: DataPipeline):
    """
    Generic path for any non-PyTorch model.
    Uses pipeline.X_*_flat arrays (shape [N, flat_cols]) which may be:
      - last-timestep only  (rf_flatten_window=False, flat_cols = n_features)
      - full window         (rf_flatten_window=True,  flat_cols = seq_len * n_features)
    The model receives whatever X_train_flat contains — no model-side changes needed.
    """
    mtype = config["model"]["type"].upper()

    banner(f"STAGE 2 — Model  [{mtype}]")
    flat_n = pipeline.X_train_flat.shape[1]
    model  = _build_model(config, flat_n)

    # Inject resolved feature names from pipeline so models (e.g. RF) can
    # print feature importance even when feature_columns is auto-detected.
    if hasattr(model, "feature_names") and not model.feature_names:
        model.feature_names = pipeline.flat_feature_names

    model.summary()

    banner("STAGE 3 — Training")
    history = model.fit(
        pipeline.X_train_flat, pipeline.y_train_flat,
        pipeline.X_val_flat,   pipeline.y_val_flat,
    )

    banner("STAGE 4 — Evaluation")
    evaluator = Evaluator(model, pipeline.normalizer, config)
    metrics   = evaluator.evaluate_flat(
        pipeline.X_test_flat, pipeline.y_test_flat
    )

    banner("STAGE 4b — ONNX Export")
    if hasattr(model, "export_onnx"):
        model.export_onnx(n_features_actual=flat_n)
    else:
        print(f"[{mtype}] No export_onnx() method — skipping ONNX export.")

    banner("STAGE 5 — Visualisation")
    viz = TrainingVisualizer(config)
    viz.plot_predictions(evaluator.y_true, evaluator.y_pred)
    # No per-epoch loss curve for sklearn models

    banner("STAGE 6 — Export")
    best_path = os.path.join(
        config["paths"]["output_dir"],
        config["outputs"]["best_model_filename"]
    )
    model.save(best_path)

    # Inject flat feature names so feature_names.txt has the full
    # flattened column list (e.g. temp_outdoor_lag0…lagN) used by C++.
    config["data"]["feature_columns"] = pipeline.flat_feature_names
    exporter  = TrainingExporter(config)
    out_paths = exporter.export_all(
        pipeline.normalizer, history, metrics, config,
        X_test=pipeline.X_test_flat,
        y_test=pipeline.y_test_flat,
    )

    return history, metrics, out_paths


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(config_path: str = "config.json") -> None:
    t_start = time.time()

    banner(f"POWER FORECASTING PIPELINE  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    config = load_config(config_path)
    mtype  = config.get("model", {}).get("type", "lstm").lower()
    os.makedirs(config["paths"]["output_dir"], exist_ok=True)
    device = select_device()

    # Validate model type early
    if mtype not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model type '{mtype}'. "
            f"Registered: {list(MODEL_REGISTRY)}. "
            f"Add model_{mtype}.py + a branch in _build_model() + an entry in MODEL_REGISTRY."
        )

    # ── Stage 1: Data (same for all models) ──────────────────────────
    banner("STAGE 1 — Data Pipeline")
    pipeline = DataPipeline(config)
    loaders  = pipeline.build()

    # ── Dispatch to correct training path ────────────────────────────
    is_pytorch = MODEL_REGISTRY[mtype]["pytorch"]
    if is_pytorch:
        history, metrics, out_paths = _run_pytorch(config, pipeline, loaders, device)
    else:
        history, metrics, out_paths = _run_sklearn(config, pipeline)

    # ── Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    banner("PIPELINE COMPLETE")
    print(f"""
  Model         : {mtype.upper()}
  Total time    : {elapsed:.1f} s  ({elapsed/60:.1f} min)
  Best val MSE  : {history['best_val_loss']:.6f}
  Test RMSE     : {metrics['rmse']:.4f} W
  Test R²       : {metrics['r2']:.4f}

  Artefacts → {config['paths']['output_dir']}
""")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Power Consumption Forecasting Pipeline"
    )
    parser.add_argument(
        "--config", type=str, default="config.json",
        help="Config JSON path (default: config.json)"
    )
    args = parser.parse_args()
    main(config_path=args.config)