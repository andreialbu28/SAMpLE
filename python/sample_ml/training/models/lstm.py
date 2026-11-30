"""
models/lstm.py
-------------
BiLSTM power forecaster implementing BaseModel.

Architecture:
    Input: [batch, seq_len, n_features]
        │
        ▼
    BiLSTM (2 layers, hidden=64/dir, dropout=0.3 inter-layer)
        │  hidden[-2] ‖ hidden[-1]  (bidirectional)
        │  hidden[-1]               (unidirectional)
        ▼
    LayerNorm(fc_in) → Dropout → Linear(fc_in→32) → GELU → Linear(32→1)
        │
        ▼
    Output: [batch, 1]  (normalised Appliances power)

ONNX export note
────────────────
The ONNX graph keeps the sequence input [batch, seq_len, n_features]. In
SystemC-AMS, sample::MLModule reads seq_len from that shape and feeds the
last seq_len feature vectors of the stream, i.e. the same windows used in
training and evaluation.
"""

import os

import numpy as np
import torch
import torch.nn as nn

from ..base_model import BaseModel


# ── Main model ────────────────────────────────────────────────────────────────
class LSTMPowerModel(BaseModel, nn.Module):

    def __init__(
        self,
        input_size:    int,
        hidden_size:   int   = 64,
        num_layers:    int   = 2,
        dropout:       float = 0.3,
        bidirectional: bool  = True,
        seq_len:       int   = 12,
        output_dir:    str   = ".",
    ):
        BaseModel.__init__(self)
        nn.Module.__init__(self)

        self.hidden_size   = hidden_size
        self.num_layers    = num_layers
        self.bidirectional = bidirectional
        self.n_directions  = 2 if bidirectional else 1
        self.seq_len       = seq_len
        self.output_dir    = output_dir

        self.lstm = nn.LSTM(
            input_size    = input_size,
            hidden_size   = hidden_size,
            num_layers    = num_layers,
            batch_first   = True,
            dropout       = dropout if num_layers > 1 else 0.0,
            bidirectional = bidirectional,
        )

        fc_in     = hidden_size * self.n_directions
        self.norm = nn.LayerNorm(fc_in)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fc_in, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self._init_weights()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, seq_len, input_size]  →  [batch, 1]"""
        _, (hidden, _) = self.lstm(x)
        if self.bidirectional:
            h = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            h = hidden[-1]
        h = self.norm(h)
        return self.head(h)

    # ------------------------------------------------------------------
    # BaseModel interface
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        X: [N, n_features] flat normalised → [N] normalised predictions.
        Repeats each row seq_len times along the time dimension.
        """
        self.eval()
        device = next(self.parameters()).device
        X_t    = torch.FloatTensor(X).unsqueeze(1).expand(-1, self.seq_len, -1)
        with torch.no_grad():
            out = self(X_t.to(device)).squeeze().cpu().numpy()
        return out if out.ndim > 0 else out.reshape(1)

    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   np.ndarray, y_val:   np.ndarray,
    ) -> dict:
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
    # ONNX export  — sequence interface [batch, seq_len, n_features] → [batch, 1]
    # ------------------------------------------------------------------

    def export_onnx(self, n_features_actual: int) -> str:
        """
        Export the network with a sequence input [batch, seq_len, n_features].

        In SystemC-AMS, sample::MLModule keeps a sliding window of the last
        seq_len feature vectors (IMLModel::required_window_size() is read from
        this input shape), so the graph sees the same windows as in training.
        Call it after loading the weights you want to deploy.
        """
        os.makedirs(self.output_dir, exist_ok=True)
        self.eval()
        device = next(self.parameters()).device
        dummy = torch.zeros(1, self.seq_len, n_features_actual, device=device)
        onnx_path = os.path.join(self.output_dir, "lstm_model.onnx")
        torch.onnx.export(
            self, dummy, onnx_path,
            opset_version=18,
            input_names=["float_input"],
            output_names=["variable"],
            dynamic_axes={"float_input": {0: "batch"}, "variable": {0: "batch"}},
            do_constant_folding=True,
        )
        print(f"[LSTM] ONNX model saved → {onnx_path}  (input [batch, {self.seq_len}, {n_features_actual}])")
        self._validate_onnx(onnx_path, n_features_actual)
        return onnx_path

    def _validate_onnx(self, onnx_path: str, n_features: int) -> None:
        """Compare ONNX Runtime and PyTorch on random windows."""
        try:
            import onnxruntime as ort
        except ImportError:
            print("[LSTM] onnxruntime not installed — skipping ORT validation.")
            return
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        x = np.random.randn(4, self.seq_len, n_features).astype(np.float32)
        ort_out = sess.run(None, {sess.get_inputs()[0].name: x})[0].ravel()
        device = next(self.parameters()).device
        with torch.no_grad():
            pt_out = self(torch.from_numpy(x).to(device)).squeeze().cpu().numpy()
        delta = float(np.max(np.abs(pt_out - ort_out)))
        print(f"[LSTM] {'✓' if delta <= 1e-4 else '⚠'} ONNX Runtime vs PyTorch max |Δ| = {delta:.2e}")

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
                pass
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
            output_dir    = config["paths"]["output_dir"],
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
  ONNX input    : [batch, {self.seq_len}, n_features]
  Output dir    : {self.output_dir}
  Total params  : {total:,}
  Trainable     : {trainable:,}
─────────────────────────────────────
""")