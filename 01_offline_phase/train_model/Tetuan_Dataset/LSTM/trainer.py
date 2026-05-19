"""
trainer.py
----------
Trainer: encapsulates the training and validation loop.

Responsibilities:
  - Epoch loop with progress bar
  - Gradient clipping
  - Best-model checkpointing
  - Early stopping
  - LR scheduler (ReduceLROnPlateau)
  - Per-epoch loss logging

Public interface:
    trainer = Trainer(model, config, device)
    history = trainer.fit(train_loader, val_loader)

    history keys:
        "train_loss"   : list[float]   – avg MSE per epoch (training)
        "val_loss"     : list[float]   – avg MSE per epoch (validation)
        "lr_history"   : list[float]   – LR at each epoch
        "best_epoch"   : int           – epoch with lowest val loss
        "best_val_loss": float

Config keys used (from config["training"]):
    epochs
    learning_rate
    weight_decay
    grad_clip_norm
    early_stopping_patience
    lr_scheduler.type
    lr_scheduler.patience
    lr_scheduler.factor
    lr_scheduler.min_lr

Config keys used (from config["outputs"]):
    best_model_filename
    final_model_filename
    (paths.output_dir used for checkpoint location)
"""

import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tqdm import tqdm


class Trainer:
    """
    Args:
        model   : LSTMPowerModel (already on device)
        config  : full config dict
        device  : torch.device
    """

    def __init__(self, model: nn.Module, config: dict, device: torch.device):
        self.model  = model
        self.device = device
        self.config = config

        t  = config["training"]
        o  = config["outputs"]
        self.output_dir = config["paths"]["output_dir"]
        os.makedirs(self.output_dir, exist_ok=True)

        # Hyper-parameters
        self.epochs       = t["epochs"]
        self.grad_clip    = t["grad_clip_norm"]
        self.patience     = t["early_stopping_patience"]
        self.best_path    = os.path.join(self.output_dir, o["best_model_filename"])
        self.final_path   = os.path.join(self.output_dir, o["final_model_filename"])

        # Loss
        self.criterion = nn.MSELoss()

        # Optimiser
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr           = t["learning_rate"],
            weight_decay = t["weight_decay"],
        )

        # LR scheduler
        sch = t["lr_scheduler"]
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode      = "min",
            patience  = sch["patience"],
            factor    = sch["factor"],
            min_lr    = sch["min_lr"],
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
    ) -> dict:
        """
        Run the full training loop.

        Returns history dict containing:
            train_loss, val_loss, lr_history, best_epoch, best_val_loss
        """
        history = {
            "train_loss": [],
            "val_loss":   [],
            "lr_history": [],
            "best_epoch": 0,
            "best_val_loss": float("inf"),
        }

        best_val_loss   = float("inf")
        patience_count  = 0
        t0              = time.time()

        epoch_bar = tqdm(range(1, self.epochs + 1), desc="Training", unit="epoch")

        for epoch in epoch_bar:
            train_loss = self._train_epoch(train_loader, epoch)
            val_loss   = self._val_epoch(val_loader)

            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["lr_history"].append(current_lr)

            epoch_bar.set_postfix({
                "train": f"{train_loss:.5f}",
                "val":   f"{val_loss:.5f}",
                "lr":    f"{current_lr:.2e}",
            })

            # ── Checkpoint best model ─────────────────────────────────
            if val_loss < best_val_loss:
                best_val_loss  = val_loss
                patience_count = 0
                history["best_epoch"]     = epoch
                history["best_val_loss"]  = best_val_loss
                self._save(self.best_path)
                tqdm.write(f"  ✓ Epoch {epoch:3d} | train={train_loss:.5f} "
                           f"val={val_loss:.5f}  ← best saved")
            else:
                patience_count += 1
                if epoch % 5 == 0:
                    tqdm.write(f"  · Epoch {epoch:3d} | train={train_loss:.5f} "
                               f"val={val_loss:.5f}  (patience {patience_count}/{self.patience})")

            # ── Early stopping ────────────────────────────────────────
            if patience_count >= self.patience:
                tqdm.write(f"\n  Early stopping triggered at epoch {epoch}")
                break

        elapsed = time.time() - t0
        self._save(self.final_path)

        print(f"""
Training complete
─────────────────────────────────────
  Epochs run    : {len(history['train_loss'])}
  Best epoch    : {history['best_epoch']}
  Best val loss : {history['best_val_loss']:.6f}
  Total time    : {elapsed:.1f} s  ({elapsed/60:.1f} min)
  Best model    → {self.best_path}
─────────────────────────────────────
""")
        return history

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _train_epoch(self, loader: DataLoader, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0

        for batch_X, batch_y in loader:
            batch_X = batch_X.to(self.device, non_blocking=True)
            batch_y = batch_y.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            preds = self.model(batch_X).squeeze()
            loss  = self.criterion(preds, batch_y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.grad_clip
            )

            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / len(loader)

    def _val_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                preds = self.model(batch_X).squeeze()
                loss  = self.criterion(preds, batch_y)
                total_loss += loss.item()

        return total_loss / len(loader)

    def _save(self, path: str) -> None:
        torch.save(self.model.state_dict(), path)