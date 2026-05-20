"""
model_lstm.py
-------------
BiLSTM power forecaster implementing BaseModel.

Renamed from model.py → model_lstm.py so that adding new model files
(model_rf.py, model_arx.py …) follows a clear naming convention and
main.py can import from whichever file config["model"]["type"] names.

The class LSTMPowerModel is unchanged — only two additions:
  1. Inherits from BaseModel
  2. Implements predict(), fit(), save(), load() from the BaseModel contract
     (fit() is a thin wrapper since training is handled by trainer.py)

Architecture:
    Input: [batch, seq_len, n_features]
        │
        ▼
    BiLSTM (2 layers, hidden=64/dir, dropout=0.3 inter-layer)
        │  hidden[-2] ‖ hidden[-1]
        ▼
    LayerNorm(128) → Dropout(0.3) → Linear(128→32) → GELU → Linear(32→1)
        │
        ▼
    Output: [batch, 1]  (normalised zone1_power)
"""

import os
import pickle

import numpy as np
import torch
import torch.nn as nn

from base_model import BaseModel


class LSTMPowerModel(BaseModel, nn.Module):

    def __init__(
        self,
        input_size:    int,
        hidden_size:   int   = 64,
        num_layers:    int   = 2,
        dropout:       float = 0.3,
        bidirectional: bool  = True,
        seq_len:       int   = 36,
    ):
        # Both parents need __init__
        BaseModel.__init__(self)
        nn.Module.__init__(self)

        self.hidden_size   = hidden_size
        self.num_layers    = num_layers
        self.bidirectional = bidirectional
        self.n_directions  = 2 if bidirectional else 1
        self.seq_len       = seq_len   # stored for predict() reshaping

        self.lstm = nn.LSTM(
            input_size    = input_size,
            hidden_size   = hidden_size,
            num_layers    = num_layers,
            batch_first   = True,
            dropout       = dropout if num_layers > 1 else 0.0,
            bidirectional = bidirectional,
        )

        fc_in    = hidden_size * self.n_directions
        self.norm = nn.LayerNorm(fc_in)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fc_in, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self._init_weights()

    # ------------------------------------------------------------------
    # nn.Module forward (used by Trainer / Evaluator DataLoader path)
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, seq_len, input_size]  →  [batch, 1]"""
        _, (hidden, _) = self.lstm(x)
        h = torch.cat([hidden[-2], hidden[-1]], dim=1)
        h = self.norm(h)
        return self.head(h)

    # ------------------------------------------------------------------
    # BaseModel interface
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        X: [N, n_features]  flat normalised matrix.
        Reshapes to [N, seq_len, n_features] (pads/truncates if needed),
        runs forward(), returns [N] numpy array.
        Called by Evaluator when using the flat test array path.
        """
        self.eval()
        device = next(self.parameters()).device
        X_t    = torch.FloatTensor(X).unsqueeze(1)   # [N, 1, F]
        # Repeat along the time dimension to fill seq_len
        X_t    = X_t.expand(-1, self.seq_len, -1)    # [N, seq_len, F]
        with torch.no_grad():
            out = self(X_t.to(device)).squeeze().cpu().numpy()
        return out if out.ndim > 0 else out.reshape(1)

    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   np.ndarray, y_val:   np.ndarray,
    ) -> dict:
        """
        The LSTM uses trainer.py for its training loop (with DataLoaders,
        gradient clipping, cosine LR, etc.).  This method is a stub that
        satisfies the BaseModel contract; it is NOT called by main.py for
        the LSTM path — Trainer.fit(train_loader, val_loader) is called
        instead.  Other models (RF, ARX) implement their full training here.
        """
        raise NotImplementedError(
            "LSTMPowerModel.fit() is not used directly. "
            "Use Trainer(model, config, device).fit(train_loader, val_loader)."
        )

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str) -> None:
        device = next(self.parameters()).device
        self.load_state_dict(torch.load(path, map_location=device))

    # ------------------------------------------------------------------
    # Weight init
    # ------------------------------------------------------------------

    def _init_weights(self):
        for name, param in self.named_parameters():
            if "lstm" in name:
                if "weight_ih" in name:
                    nn.init.xavier_uniform_(param.data)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(param.data)
                elif "bias" in name:
                    param.data.fill_(0)
                    n = param.size(0)
                    param.data[n // 4 : n // 2].fill_(1.0)
            elif "norm" in name:
                pass   # LayerNorm: leave defaults (weight=1, bias=0)
            elif "weight" in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param.data)
            elif "bias" in name:
                param.data.fill_(0)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: dict, n_features: int) -> "LSTMPowerModel":
        m = config["model"]
        return cls(
            input_size    = n_features,
            hidden_size   = m["hidden_size"],
            num_layers    = m["num_layers"],
            dropout       = m["dropout"],
            bidirectional = m["bidirectional"],
            seq_len       = config["data"]["sequence_length"],
        )

    def summary(self) -> None:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"""
Model Summary  [LSTM]
─────────────────────────────────────
  Architecture  : {'Bi' if self.bidirectional else ''}LSTM + LayerNorm
  Hidden size   : {self.hidden_size} × {self.n_directions} dirs = {self.hidden_size * self.n_directions} combined
  Layers        : {self.num_layers}
  Seq length    : {self.seq_len}
  Total params  : {total:,}
  Trainable     : {trainable:,}
─────────────────────────────────────
""")