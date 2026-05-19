# train_real_fixed2_debug.py

# ============================================================
# IMPORTS
# ============================================================

import os
import warnings
import pandas as pd
import numpy as np

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from tqdm import tqdm

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================

SEQ_LEN = 24                 # 24 timesteps = 4 hours
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 15

DATA_PATH = 'preprocessing_phase_output/cleaned_power_data.csv'

print("=" * 80)
print("STARTING LSTM TRAINING PIPELINE")
print("=" * 80)

# ============================================================
# STEP 1 - DATASET CLASS
# ============================================================

class PowerDataset(Dataset):

    """
    PyTorch Dataset wrapper.

    This class converts numpy arrays into tensors and allows
    DataLoader to iterate over batches efficiently.
    """

    def __init__(self, features, targets):

        print("\n[Dataset] Initializing dataset...")

        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets)

        print(f"  Features tensor shape: {self.features.shape}")
        print(f"  Targets tensor shape : {self.targets.shape}")

    def __len__(self):

        # Total number of samples
        return len(self.targets)

    def __getitem__(self, idx):

        # Returns one sample
        return self.features[idx], self.targets[idx]


# ============================================================
# STEP 2 - MODEL DEFINITION
# ============================================================

class LSTMPowerModel(nn.Module):

    """
    Bidirectional LSTM for power forecasting.

    Input:
        [batch_size, sequence_length, features]

    Output:
        predicted power consumption
    """

    def __init__(
        self,
        input_size,
        hidden_size=128,
        num_layers=2,
        dropout=0.2
    ):

        super().__init__()

        print("\n[Model] Building LSTM model...")
        print(f"  Input size  : {input_size}")
        print(f"  Hidden size : {hidden_size}")
        print(f"  Num layers  : {num_layers}")
        print(f"  Dropout     : {dropout}")

        # ----------------------------------------------------
        # LSTM Layer
        # ----------------------------------------------------

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )

        # ----------------------------------------------------
        # Fully Connected Layers
        # ----------------------------------------------------

        self.dropout = nn.Dropout(dropout)

        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

        self.relu = nn.ReLU()

        print("✅ Model created successfully")

    def forward(self, x):

        """
        Forward pass explanation:

        Input:
            x shape =
            [batch_size, seq_len, features]

        Example:
            [64, 24, 11]
        """

        # Debug shape
        # Uncomment if needed:
        # print(f"Forward input shape: {x.shape}")

        # ----------------------------------------------------
        # LSTM FORWARD PASS
        # ----------------------------------------------------

        lstm_out, (hidden, cell) = self.lstm(x)

        """
        hidden shape:
        [num_layers * num_directions, batch, hidden_size]

        Example:
        [4, 64, 128]

        Because:
            2 layers
            bidirectional = 2 directions
            2 * 2 = 4
        """

        # Forward hidden state
        hidden_forward = hidden[-2, :, :]

        # Backward hidden state
        hidden_backward = hidden[-1, :, :]

        # Concatenate forward + backward features
        hidden_concat = torch.cat(
            (hidden_forward, hidden_backward),
            dim=1
        )

        # ----------------------------------------------------
        # FULLY CONNECTED NETWORK
        # ----------------------------------------------------

        out = self.dropout(hidden_concat)

        out = self.fc1(out)
        out = self.relu(out)

        out = self.dropout(out)

        out = self.fc2(out)
        out = self.relu(out)

        out = self.fc3(out)

        return out


# ============================================================
# STEP 3 - LOAD DATA
# ============================================================

print("\n" + "=" * 80)
print("STEP 3 - LOADING DATA")
print("=" * 80)

try:

    df = pd.read_csv(DATA_PATH)

    print("✅ CSV loaded successfully")

except Exception as e:

    print("❌ Failed to load CSV")
    print(e)
    raise

# Parse timestamp
df['timestamp'] = pd.to_datetime(df['timestamp'])

print(f"\nDataset shape: {df.shape}")
print(f"Date range   : {df['timestamp'].min()} -> {df['timestamp'].max()}")

print("\nDataset preview:")
print(df.head(3))

# ============================================================
# STEP 4 - FEATURE SELECTION
# ============================================================

print("\n" + "=" * 80)
print("STEP 4 - FEATURE SELECTION")
print("=" * 80)

feature_columns = [
    'temp_outdoor',
    'humidity',
    'wind_speed',
    'solar_rad',
    'rainfall',
    'zone2_power',
    'zone3_power',
    'hour_sin',
    'hour_cos',
    'dow_sin',
    'dow_cos'
]

# Verify existing columns
available_features = [
    col for col in feature_columns
    if col in df.columns
]

missing_features = [
    col for col in feature_columns
    if col not in df.columns
]

print(f"Available features ({len(available_features)}):")
print(available_features)

if len(missing_features) > 0:
    print("\n⚠️ Missing features:")
    print(missing_features)

# ============================================================
# STEP 5 - EXTRACT FEATURES/TARGET
# ============================================================

print("\n" + "=" * 80)
print("STEP 5 - EXTRACT FEATURES/TARGET")
print("=" * 80)

features = df[available_features].values
target = df['zone1_power'].values

print(f"Features shape: {features.shape}")
print(f"Target shape  : {target.shape}")

print("\nTarget statistics:")
print(f"  Min  : {target.min():.2f}")
print(f"  Mean : {target.mean():.2f}")
print(f"  Max  : {target.max():.2f}")

# ============================================================
# STEP 6 - CREATE SEQUENCES
# ============================================================

print("\n" + "=" * 80)
print("STEP 6 - CREATING TIME SERIES SEQUENCES")
print("=" * 80)

def create_sequences(features, target, seq_len):

    """
    Converts raw time series into supervised learning samples.

    Example:
        Input sequence:
            t0 -> t23

        Target:
            t24
    """

    X = []
    y = []

    print("Creating sliding windows...")

    for i in range(len(features) - seq_len - 1):

        # Sequence window
        seq_x = features[i:i + seq_len]

        # Future target
        seq_y = target[i + seq_len]

        X.append(seq_x)
        y.append(seq_y)

        # Debug first few sequences
        if i < 2:

            print(f"\nSequence example #{i}")

            print(f"Input shape : {seq_x.shape}")
            print(f"Target value: {seq_y:.2f}")

    return np.array(X), np.array(y)

X, y = create_sequences(features, target, SEQ_LEN)

print("\n✅ Sequence generation completed")

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

"""
Expected shape:

X:
[samples, sequence_length, num_features]

Example:
[50000, 24, 11]
"""

# ============================================================
# STEP 7 - NORMALIZATION
# ============================================================

print("\n" + "=" * 80)
print("STEP 7 - NORMALIZATION")
print("=" * 80)

scaler_X = StandardScaler()
scaler_y = StandardScaler()

print("Flattening sequences for normalization...")

"""
Why flatten?

StandardScaler expects:
    [samples, features]

But X is:
    [samples, seq_len, features]

So we reshape temporarily.
"""

X_flat = X.reshape(-1, X.shape[-1])

print(f"Flattened shape: {X_flat.shape}")

print("\nFitting feature scaler...")

X_scaled = scaler_X.fit_transform(X_flat)

# Reshape back
X = X_scaled.reshape(X.shape)

print("✅ Feature normalization completed")

# Normalize targets
print("\nNormalizing targets...")

y_scaled = scaler_y.fit_transform(
    y.reshape(-1, 1)
).flatten()

print("✅ Target normalization completed")

print("\nScaler statistics:")
print(f"Target mean: {scaler_y.mean_[0]:.2f}")
print(f"Target std : {scaler_y.scale_[0]:.2f}")

# Save normalization params
np.savetxt("norm_mean.txt", scaler_X.mean_)
np.savetxt("norm_std.txt", scaler_X.scale_)

# Save target normalization parameters (needed by SystemC simulator)
np.savetxt("target_norm.txt",
           np.array([scaler_y.mean_[0], scaler_y.scale_[0]]))

print("✅ Saved normalization parameters")
print(f"   Feature mean/std -> norm_mean.txt / norm_std.txt")
print(f"   Target  mean={scaler_y.mean_[0]:.4f}  std={scaler_y.scale_[0]:.4f} -> target_norm.txt")

# ============================================================
# STEP 8 - TRAIN/VAL/TEST SPLIT
# ============================================================

print("\n" + "=" * 80)
print("STEP 8 - DATA SPLITTING")
print("=" * 80)

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y_scaled,
    test_size=0.3,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42
)

print("✅ Dataset split completed")

print(f"""
Train samples : {len(X_train)}
Validation    : {len(X_val)}
Test          : {len(X_test)}
""")

# ============================================================
# STEP 9 - DATALOADERS
# ============================================================

print("\n" + "=" * 80)
print("STEP 9 - BUILDING DATALOADERS")
print("=" * 80)

train_dataset = PowerDataset(X_train, y_train)
val_dataset = PowerDataset(X_val, y_val)
test_dataset = PowerDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE
)

print("✅ DataLoaders ready")

# ============================================================
# STEP 10 - MODEL INITIALIZATION
# ============================================================

print("\n" + "=" * 80)
print("STEP 10 - INITIALIZING MODEL")
print("=" * 80)

device = torch.device(
    'cuda'
    if torch.cuda.is_available()
    else 'cpu'
)

print(f"Selected device: {device}")

if torch.cuda.is_available():

    print(f"GPU name: {torch.cuda.get_device_name(0)}")

else:

    print("⚠️ CUDA not available -> using CPU")

model = LSTMPowerModel(
    input_size=len(available_features),
    hidden_size=128,
    num_layers=2,
    dropout=0.2
)

model.to(device)

# Loss function
criterion = nn.MSELoss()

# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-5
)

# Scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    patience=10,
    factor=0.5
)

# Count parameters
total_params = sum(
    p.numel()
    for p in model.parameters()
)

print(f"\nTotal parameters: {total_params:,}")

# ============================================================
# STEP 11 - TRAINING LOOP
# ============================================================

print("\n" + "=" * 80)
print("STEP 11 - TRAINING")
print("=" * 80)

train_losses = []
val_losses = []

best_val_loss = float('inf')
patience_counter = 0

epoch_bar = tqdm(
    range(EPOCHS),
    desc="Training Progress",
    unit="epoch"
)

for epoch in epoch_bar:

    print(f"\n{'-'*60}")
    print(f"STARTING EPOCH {epoch+1}/{EPOCHS}")
    print(f"{'-'*60}")

    # ========================================================
    # TRAINING PHASE
    # ========================================================

    model.train()

    train_loss = 0

    train_bar = tqdm(
        train_loader,
        desc=f"Train Epoch {epoch+1}",
        leave=False
    )

    for batch_idx, (batch_X, batch_y) in enumerate(train_bar):

        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        # Debug shapes
        if epoch == 0 and batch_idx == 0:

            print("\nDEBUG FIRST BATCH")
            print(f"batch_X shape: {batch_X.shape}")
            print(f"batch_y shape: {batch_y.shape}")

        # Reset gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(batch_X)

        # Compute loss
        loss = criterion(
            outputs.squeeze(),
            batch_y
        )

        # Backpropagation
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        # Update weights
        optimizer.step()

        train_loss += loss.item()

        train_bar.set_postfix({
            'loss': f'{loss.item():.6f}'
        })

    # ========================================================
    # VALIDATION PHASE
    # ========================================================

    model.eval()

    val_loss = 0

    with torch.no_grad():

        for batch_X, batch_y in val_loader:

            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            outputs = model(batch_X)

            loss = criterion(
                outputs.squeeze(),
                batch_y
            )

            val_loss += loss.item()

    # Average losses
    avg_train_loss = train_loss / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)

    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)

    # Scheduler update
    scheduler.step(avg_val_loss)

    print(f"\nEpoch Summary:")
    print(f"Train Loss : {avg_train_loss:.6f}")
    print(f"Val Loss   : {avg_val_loss:.6f}")

    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss

        torch.save(
            model.state_dict(),
            "best_model.pt"
        )

        print("✅ New best model saved")

        patience_counter = 0

    else:

        patience_counter += 1

        print(f"Patience counter: {patience_counter}")

    # ========================================================
    # EARLY STOPPING
    # ========================================================

    if patience_counter >= EARLY_STOPPING_PATIENCE:

        print("\n EARLY STOPPING TRIGGERED")

        break

print("\n✅ TRAINING COMPLETED")