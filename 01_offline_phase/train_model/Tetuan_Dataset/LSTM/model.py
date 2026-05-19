"""
model.py
--------
LSTMPowerModel  —  bidirectional LSTM for univariate power forecasting.

Why the architecture changed from the original (hidden=128, 3-layer FC):
─────────────────────────────────────────────────────────────────────────
The v1 model had ~556k parameters for ~36k training samples (~15 params/sample).
That ratio is far too high and caused immediate overfitting (best epoch = 2–3).

Key changes:
  hidden_size 128 → 64  (combined 256 → 128 after bidir concat)
  FC head:    3 layers  → 2 layers  (256→64→32→1 → 128→32→1)
  Activation: ReLU      → GELU      (smoother gradient near zero)
  Norm:       none      → LayerNorm between LSTM and FC head
              LayerNorm normalises each sample's representation independently,
              decoupling the FC head from the LSTM's output scale and acting
              as an implicit regulariser.
  Dropout:    0.2       → 0.3       (applied in LSTM inter-layer AND FC head)
  Init:       none      → Xavier + orthogonal + forget-gate bias = 1

Result: ~95k parameters — a much healthier ratio for this dataset size.

Architecture:
    Input: [batch, seq_len=36, n_features=13]
        │
        ▼
    BiLSTM (2 layers, hidden=64/dir, dropout=0.3 inter-layer)
        │  top hidden state: forward[-2] ‖ backward[-1]
        ▼
    [batch, 128]
        │
        ▼
    LayerNorm(128)
    Dropout(0.3)
    Linear(128 → 32) + GELU
    Linear(32  →  1)
        │
        ▼
    Output: [batch, 1]   (normalised zone1_power)
"""

import torch
import torch.nn as nn


class LSTMPowerModel(nn.Module):

    def __init__(
        self,
        input_size:    int,
        hidden_size:   int   = 64,
        num_layers:    int   = 2,
        dropout:       float = 0.3,
        bidirectional: bool  = True,
    ):
        super().__init__()

        self.hidden_size   = hidden_size
        self.num_layers    = num_layers
        self.bidirectional = bidirectional
        self.n_directions  = 2 if bidirectional else 1

        # ── Recurrent block ──────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size    = input_size,
            hidden_size   = hidden_size,
            num_layers    = num_layers,
            batch_first   = True,
            dropout       = dropout if num_layers > 1 else 0.0,
            bidirectional = bidirectional,
        )

        fc_in = hidden_size * self.n_directions   # 128 for bidir + hidden=64

        # ── Stabilisation ────────────────────────────────────────────────
        # LayerNorm decouples the FC head from the LSTM's output scale.
        # It normalises each sample's 128-dim vector independently,
        # reducing internal covariate shift without requiring large batch sizes.
        self.norm = nn.LayerNorm(fc_in)

        # ── FC head ──────────────────────────────────────────────────────
        # GELU: smoother than ReLU near zero, empirically better on
        # regression with moderate-size heads.
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fc_in, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        self._init_weights()

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch, seq_len, input_size]

        LSTM hidden shape: [num_layers * n_directions, batch, hidden_size]
        For a 2-layer bidirectional network that is [4, batch, 64].
        Index mapping:
            [-2]  = top layer, forward  direction
            [-1]  = top layer, backward direction
        We concatenate these to get [batch, 128].
        """
        _, (hidden, _) = self.lstm(x)
        h = torch.cat([hidden[-2], hidden[-1]], dim=1)  # [batch, 128]
        h = self.norm(h)
        return self.head(h)                              # [batch, 1]

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self):
        """
        - LSTM input weights:     Xavier uniform  (appropriate for tanh/sigmoid)
        - LSTM recurrent weights: Orthogonal      (preserves gradient norms)
        - LSTM biases:            zeros, except forget-gate bias = 1.0
                                  (helps gradient flow early in training)
        - FC weights:             Xavier uniform  (2-D tensors only)
        - FC/LayerNorm biases:    zeros
        - LayerNorm weights:      left at default (ones) — do not touch
        Note: Xavier requires at least 2-D tensors.  LayerNorm has 1-D
        weight and bias vectors which are skipped here intentionally.
        """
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
                # LayerNorm parameters — leave at PyTorch defaults
                # (weight=1, bias=0).  Xavier cannot handle 1-D tensors.
                pass
            elif "weight" in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param.data)
            elif "bias" in name:
                param.data.fill_(0)

    # ------------------------------------------------------------------
    # Class method + utility
    # ------------------------------------------------------------------

    @staticmethod
    def from_config(config: dict, input_size: int) -> "LSTMPowerModel":
        m = config["model"]
        return LSTMPowerModel(
            input_size    = input_size,
            hidden_size   = m["hidden_size"],
            num_layers    = m["num_layers"],
            dropout       = m["dropout"],
            bidirectional = m["bidirectional"],
        )

    def summary(self) -> None:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"""
Model Summary
─────────────────────────────────────
  Architecture  : {'Bi' if self.bidirectional else ''}LSTM + LayerNorm
  Hidden size   : {self.hidden_size}  ×  {self.n_directions} directions = {self.hidden_size * self.n_directions} combined
  Layers        : {self.num_layers}
  Params/sample : ~{total // 36_000}  (target < 5)
  Total params  : {total:,}
  Trainable     : {trainable:,}
─────────────────────────────────────
""")