# Trainer

**File:** `trainer.py`

PyTorch training loop for LSTM (and any future `nn.Module` model). The sklearn
path does not use this class.

## Responsibilities

- Epoch loop with `DataLoader` batching
- Gradient clipping (`clip_grad_norm_`)
- LR scheduling (`CosineAnnealingWarmRestarts` with linear warmup)
- Best-epoch checkpointing
- Early stopping

## LR schedule

```
Epoch 1..warmup_epochs:   LR ramps linearly from 0 → learning_rate
Epoch warmup_epochs+1..:  CosineAnnealingWarmRestarts(T_0, T_mult)
```

The warmup prevents large gradient steps at the start of training when model
weights are random and the gradient signal is noisy.

## History dict

```python
{
    "train_loss":    [...],   # MSE per epoch
    "val_loss":      [...],
    "lr_history":    [...],
    "best_epoch":    int,
    "best_val_loss": float,
}
```

## Config keys consumed

```json
"training": {
  "epochs":                   200,
  "batch_size":               256,
  "learning_rate":            0.001,
  "weight_decay":             1e-4,
  "grad_clip_norm":           1.0,
  "early_stopping_patience":  20,
  "warmup_epochs":            5,
  "lr_T0":                    50,
  "lr_T_mult":                2
}
```