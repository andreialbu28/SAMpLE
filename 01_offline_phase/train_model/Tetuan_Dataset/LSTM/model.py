"""
model.py
--------
LSTMPowerModel: bidirectional LSTM for univariate power forecasting.

Architecture:
    BiLSTM (2 layers, hidden=128, dropout=0.2)
        └── last hidden state (forward + backward concatenated)
            └── FC(256 → 64) + ReLU + Dropout
                └── FC(64 → 32) + ReLU
                    └── FC(32 → 1)   ← predicted power (normalised)

Config keys used (from config["model"]):
    hidden_size   : int   – LSTM hidden units per direction
    num_layers    : int   – stacked LSTM layers
    dropout       : float – applied between LSTM layers and in FC head
    bidirectional : bool  – whether to use a bidirectional LSTM
"""

import torch
import torch.nn as nn


class LSTMPowerModel(nn.Module):
    """
    Bidirectional LSTM power consumption forecaster.

    Args:
        input_size  : number of input features (set automatically by DataPipeline)
        hidden_size : LSTM hidden units per direction          (config: model.hidden_size)
        num_layers  : stacked LSTM layers                      (config: model.num_layers)
        dropout     : dropout probability (LSTM + FC head)     (config: model.dropout)
        bidirectional: use bidirectional LSTM                  (config: model.bidirectional)

    Input tensor:  [batch, seq_len, input_size]
    Output tensor: [batch, 1]   (normalised power prediction)
    """

    def __init__(
        self,
        input_size:   int,
        hidden_size:  int   = 128,
        num_layers:   int   = 2,
        dropout:      float = 0.2,
        bidirectional: bool = True,
    ):
        super().__init__()

        self.hidden_size   = hidden_size
        self.num_layers    = num_layers
        self.bidirectional = bidirectional
        self.n_directions  = 2 if bidirectional else 1

        # ── Recurrent block ──────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size   = input_size,
            hidden_size  = hidden_size,
            num_layers   = num_layers,
            batch_first  = True,
            dropout      = dropout if num_layers > 1 else 0.0,
            bidirectional= bidirectional,
        )

        # ── Fully connected head ─────────────────────────────────────
        fc_input = hidden_size * self.n_directions   # 256 for bidir

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fc_input, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

        self._init_weights()

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch, seq_len, input_size]

        We take only the last hidden state (not the full output sequence)
        because we are doing many-to-one regression (one future value).

        hidden shape after LSTM:
            [num_layers * n_directions, batch, hidden_size]

        For a 2-layer bidirectional network (4 direction-layer combinations):
            index 0 → layer 1, forward
            index 1 → layer 1, backward
            index 2 → layer 2, forward   ← top-layer forward
            index 3 → layer 2, backward  ← top-layer backward

        We concatenate indices [-2] and [-1] to get the top-layer
        hidden state from both directions: shape [batch, hidden_size * 2].
        """
        _, (hidden, _) = self.lstm(x)

        # Top-layer hidden states from both directions
        h_fwd = hidden[-2]              # [batch, hidden_size]
        h_bwd = hidden[-1]              # [batch, hidden_size]
        h     = torch.cat([h_fwd, h_bwd], dim=1)   # [batch, hidden*2]

        return self.head(h)             # [batch, 1]

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _init_weights(self):
        """Xavier uniform for FC layers; orthogonal for LSTM weights."""
        for name, param in self.named_parameters():
            if "lstm" in name:
                if "weight_ih" in name:
                    nn.init.xavier_uniform_(param.data)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(param.data)
                elif "bias" in name:
                    param.data.fill_(0)
                    # Set forget-gate bias to 1 (helps gradient flow)
                    n = param.size(0)
                    param.data[n // 4 : n // 2].fill_(1)
            elif "weight" in name:
                nn.init.xavier_uniform_(param.data)
            elif "bias" in name:
                param.data.fill_(0)

    @staticmethod
    def from_config(config: dict, input_size: int) -> "LSTMPowerModel":
        """Construct the model directly from config dict."""
        m = config["model"]
        return LSTMPowerModel(
            input_size   = input_size,
            hidden_size  = m["hidden_size"],
            num_layers   = m["num_layers"],
            dropout      = m["dropout"],
            bidirectional= m["bidirectional"],
        )

    def summary(self) -> None:
        total  = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"""
Model Summary
─────────────────────────────────────
  Architecture  : {'Bi' if self.bidirectional else ''}LSTM
  Hidden size   : {self.hidden_size}  ×  {self.n_directions} directions
  Layers        : {self.num_layers}
  Total params  : {total:,}
  Trainable     : {trainable:,}
─────────────────────────────────────
""")