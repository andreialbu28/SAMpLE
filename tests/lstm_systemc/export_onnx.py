import torch
import torch.nn as nn

SEQ_LEN = 24
INPUT_SIZE = 11

# SAME MODEL AS TRAINING
class LSTMPowerModel(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=128,
        num_layers=2,
        dropout=0.2
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

        self.relu = nn.ReLU()

    def forward(self, x):

        lstm_out, (hidden, cell) = self.lstm(x)

        hidden_forward = hidden[-2, :, :]
        hidden_backward = hidden[-1, :, :]

        hidden_concat = torch.cat(
            (hidden_forward, hidden_backward),
            dim=1
        )

        out = self.dropout(hidden_concat)

        out = self.relu(self.fc1(out))
        out = self.dropout(out)

        out = self.relu(self.fc2(out))

        out = self.fc3(out)

        return out


print("Loading model...")

model = LSTMPowerModel(INPUT_SIZE)

model.load_state_dict(
    torch.load(
        "model.pt",
        map_location=torch.device("cpu")
    )
)

model.eval()

print("Model loaded successfully!")

dummy_input = torch.randn(1, SEQ_LEN, INPUT_SIZE)

print("Exporting ONNX...")

torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    },
    opset_version=13
)

print("✅ ONNX model exported successfully!")