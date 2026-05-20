"""
trainer.py
----------
Trainer  —  training loop, LR scheduling, checkpointing, early stopping.

Why the scheduler changed:
─────────────────────────────────────────────────────────────────────────
ReduceLROnPlateau(patience=10) was inert in previous runs because the
best epoch was 2–3 and early stopping fired at 17–18.  The LR only
dropped once around epoch 12, well after the model had already overfit.

CosineAnnealingWarmRestarts(T_0=15) cycles the LR continuously:
  · Warmup  epochs 1–5:  LR ramps from lr/10  → lr     (prevents the
    large epoch-1 step that locks the model into a shallow minimum)
  · Restart  epoch 20:   LR resets to lr (escapes plateau)
  · Restart  epoch 50:   next restart (period doubled by T_mult=2)
  · ...

This means training is always active — no flat plateau where nothing
improves for 15 epochs before the scheduler does anything.

Additional stabilisation:
  · batch_size 64 → 256:  smoother gradient estimates, less variance
  · grad_clip 1.0 → 0.5:  tighter clipping reduces noisy early updates
  · weight_decay 1e-5 → 5e-4: stronger L2 regularisation
"""

import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class Trainer:

    def __init__(self, model: nn.Module, config: dict, device: torch.device):
        self.model   = model
        self.device  = device

        t = config["training"]
        o = config["outputs"]
        self.output_dir    = config["paths"]["output_dir"]
        os.makedirs(self.output_dir, exist_ok=True)

        self.epochs        = t["epochs"]
        self.grad_clip     = t["grad_clip_norm"]
        self.patience      = t["early_stopping_patience"]
        self.warmup_epochs = t.get("warmup_epochs", 0)
        self.base_lr       = t["learning_rate"]
        self.best_path     = os.path.join(self.output_dir, o["best_model_filename"])
        self.final_path    = os.path.join(self.output_dir, o["final_model_filename"])

        self.criterion = nn.MSELoss()

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr           = self.base_lr,
            weight_decay = t["weight_decay"],
        )

        sch = t["lr_scheduler"]
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0     = sch["T_0"],
            T_mult  = sch["T_mult"],
            eta_min = sch["eta_min"],
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict:
        history = {
            "train_loss":   [],
            "val_loss":     [],
            "lr_history":   [],
            "best_epoch":   0,
            "best_val_loss": float("inf"),
        }

        best_val_loss  = float("inf")
        patience_count = 0
        t0             = time.time()

        print(f"  {'Epoch':>5}  {'Train MSE':>10}  {'Val MSE':>10}  {'LR':>10}  Note")
        print("  " + "─" * 58)

        for epoch in range(1, self.epochs + 1):

            # ── Linear warmup ──────────────────────────────────────────
            # During warmup the cosine scheduler is bypassed and LR is
            # set manually.  This prevents the large gradient step at
            # epoch 1 that caused the model to find a shallow minimum
            # immediately and never escape it.
            if epoch <= self.warmup_epochs:
                warmup_lr = self.base_lr * (epoch / self.warmup_epochs)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = warmup_lr

            train_loss = self._train_epoch(train_loader)
            val_loss   = self._val_epoch(val_loader)
            current_lr = self.optimizer.param_groups[0]["lr"]

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["lr_history"].append(current_lr)

            # Cosine scheduler steps after warmup completes
            if epoch > self.warmup_epochs:
                self.scheduler.step(epoch - self.warmup_epochs)

            # ── Checkpoint ─────────────────────────────────────────────
            note = ""
            if val_loss < best_val_loss:
                best_val_loss  = val_loss
                patience_count = 0
                history["best_epoch"]     = epoch
                history["best_val_loss"]  = best_val_loss
                self._save(self.best_path)
                note = "✓ best"
            else:
                patience_count += 1
                if patience_count >= self.patience:
                    note = "★ STOP"

            print(f"  {epoch:>5}  {train_loss:>10.5f}  {val_loss:>10.5f}  "
                  f"{current_lr:>10.2e}  {note}")

            if patience_count >= self.patience:
                break

        elapsed = time.time() - t0
        self._save(self.final_path)

        print(f"""
Training complete
─────────────────────────────────────
  Epochs run    : {len(history['train_loss'])}
  Best epoch    : {history['best_epoch']}
  Best val MSE  : {history['best_val_loss']:.6f}
  Elapsed       : {elapsed:.1f} s  ({elapsed/60:.1f} min)
  Best weights  → {self.best_path}
─────────────────────────────────────
""")
        return history

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total = 0.0
        for batch_X, batch_y in loader:
            batch_X = batch_X.to(self.device, non_blocking=True)
            batch_y = batch_y.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            preds = self.model(batch_X).squeeze()
            loss  = self.criterion(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            total += loss.item()
        return total / len(loader)

    def _val_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        total = 0.0
        with torch.no_grad():
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)
                preds   = self.model(batch_X).squeeze()
                total  += self.criterion(preds, batch_y).item()
        return total / len(loader)

    def _save(self, path: str) -> None:
        torch.save(self.model.state_dict(), path)