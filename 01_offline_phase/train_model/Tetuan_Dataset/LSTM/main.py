"""
main.py
-------
Entrypoint for the LSTM power forecasting training pipeline.

Runs 6 stages in order:
    1. Data Pipeline   – load, sequence, normalise, split → DataLoaders
    2. Model           – build BiLSTM from config
    3. Training        – fit with early stopping, checkpoint best weights
    4. Evaluation      – test set metrics (RMSE, MAE, MAPE, R²)
    5. Visualisation   – loss curves, prediction plots
    6. Export          – normalisation params, training log, text report

Usage:
    python main.py
    python main.py --config path/to/config.json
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
from model         import LSTMPowerModel
from trainer       import Trainer
from evaluator     import Evaluator
from visualizer    import TrainingVisualizer
from exporter      import TrainingExporter

warnings.filterwarnings("ignore")

SEP = "=" * 70


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    if not os.path.exists(path):
        print(f"[ERROR] Config not found: {path}")
        sys.exit(1)
    with open(path) as f:
        cfg = json.load(f)
    print(f"[Config] Loaded   : {path}")
    print(f"[Config] Dataset  : {cfg['paths']['dataset']}")
    print(f"[Config] Output   : {cfg['paths']['output_dir']}")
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
        print("[Device] CPU  ⚠ training will be slow for large datasets")
    return device


def banner(title: str) -> None:
    print(f"\n{SEP}\n  {title}\n{SEP}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(config_path: str = "config.json") -> None:
    t_start = time.time()

    banner(f"LSTM POWER FORECASTING  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    config = load_config(config_path)
    os.makedirs(config["paths"]["output_dir"], exist_ok=True)
    device = select_device()

    # ── Stage 1: Data ────────────────────────────────────────────────
    banner("STAGE 1 — Data Pipeline")
    pipeline = DataPipeline(config)
    train_loader, val_loader, test_loader = pipeline.build()

    # ── Stage 2: Model ───────────────────────────────────────────────
    banner("STAGE 2 — Model")
    model = LSTMPowerModel.from_config(config, input_size=pipeline.n_features)
    model.to(device)
    model.summary()

    # ── Stage 3: Training ────────────────────────────────────────────
    banner("STAGE 3 — Training")
    trainer = Trainer(model, config, device)
    history = trainer.fit(train_loader, val_loader)

    # ── Stage 4: Evaluation ──────────────────────────────────────────
    banner("STAGE 4 — Evaluation")

    # Load best checkpoint for evaluation
    best_path = os.path.join(
        config["paths"]["output_dir"],
        config["outputs"]["best_model_filename"]
    )
    model.load_state_dict(torch.load(best_path, map_location=device))
    print(f"[Evaluation] Best weights loaded from {best_path}")

    evaluator = Evaluator(model, pipeline.normalizer, config, device)
    metrics   = evaluator.evaluate(test_loader)

    # ── Stage 5: Visualisation ───────────────────────────────────────
    banner("STAGE 5 — Visualisation")
    viz = TrainingVisualizer(config)
    viz.plot_loss_curve(history)
    viz.plot_predictions(evaluator.y_true, evaluator.y_pred)

    # ── Stage 6: Export ──────────────────────────────────────────────
    banner("STAGE 6 — Export")
    exporter  = TrainingExporter(config)
    out_paths = exporter.export_all(pipeline.normalizer, history, metrics, config)

    # ── Summary ──────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    banner("PIPELINE COMPLETE")
    print(f"""
  Total time    : {elapsed:.1f} s  ({elapsed/60:.1f} min)
  Best epoch    : {history['best_epoch']}  /  {len(history['train_loss'])} run
  Best val MSE  : {history['best_val_loss']:.6f}
  Test RMSE     : {metrics['rmse']:.4f} W
  Test R²       : {metrics['r2']:.4f}

  Artefacts
  ─────────────────────────────────────
  Best model    → {best_path}
  Loss curve    → {out_paths.get('report', '').replace('training_report.txt', config['outputs']['loss_plot_filename'])}
  Report        → {out_paths['report']}
""")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LSTM Power Consumption Forecasting Pipeline"
    )
    parser.add_argument(
        "--config", type=str, default="config.json",
        help="Path to config JSON (default: config.json)"
    )
    args = parser.parse_args()
    main(config_path=args.config)