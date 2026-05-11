# train_lstm_dvcon_fixed.py
"""
train_lstm_dvcon_fixed.py
-------------------------
Fixed version for DVCOn dataset with class imbalance handling.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import os
import warnings
warnings.filterwarnings("ignore")

# ============================================================================
# Configuration
# ============================================================================
SEQ_LEN = 16                # Number of past timesteps to look back
HIDDEN_SIZE = 64
NUM_LAYERS = 2
EMBED_DIM = 16
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001
TEST_SPLIT = 0.15
VAL_SPLIT = 0.15

# Output directory
OUTPUT_DIR = "lstm_artifacts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================================
# Dataset Class
# ============================================================================
class PowerTimeSeriesDataset(Dataset):
    """Creates sliding windows from sequence data."""
    
    def __init__(self, state_sequences, power_sequences, targets, state_labels=None):
        """
        Args:
            state_sequences: (N, seq_len) - state IDs
            power_sequences: (N, seq_len) - scaled power values
            targets: (N,) - next power value (scaled)
            state_labels: (N,) - state for each sequence (for weighting)
        """
        self.state_sequences = torch.LongTensor(state_sequences)
        self.power_sequences = torch.FloatTensor(power_sequences)
        self.targets = torch.FloatTensor(targets)
        self.state_labels = torch.LongTensor(state_labels) if state_labels is not None else None
    
    def __len__(self):
        return len(self.targets)
    
    def __getitem__(self, idx):
        if self.state_labels is not None:
            return (self.state_sequences[idx], self.power_sequences[idx], 
                    self.targets[idx], self.state_labels[idx])
        return self.state_sequences[idx], self.power_sequences[idx], self.targets[idx]

# ============================================================================
# LSTM Model
# ============================================================================
class PowerLSTM(nn.Module):
    """
    LSTM model for power prediction.
    """
    
    def __init__(self, num_states, embed_dim=16, hidden_size=64, 
                 num_layers=2, dropout=0.0):
        super(PowerLSTM, self).__init__()
        
        self.num_states = num_states
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # State embedding layer
        self.state_embed = nn.Embedding(num_states, embed_dim)
        
        # LSTM: input size = embed_dim + 1 (power)
        self.lstm = nn.LSTM(
            input_size=embed_dim + 1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output layer
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, state_ids, power_scaled):
        """
        Args:
            state_ids: (batch, seq_len) - integer state indices
            power_scaled: (batch, seq_len) - normalized power values
        
        Returns:
            pred_scaled: (batch, 1) - predicted next power (scaled)
        """
        # Embed states: (batch, seq_len, embed_dim)
        state_embedded = self.state_embed(state_ids)
        
        # Expand power to (batch, seq_len, 1)
        power_expanded = power_scaled.unsqueeze(-1)
        
        # Concatenate along feature dimension
        lstm_input = torch.cat([state_embedded, power_expanded], dim=-1)
        
        # LSTM forward
        lstm_out, _ = self.lstm(lstm_input)
        
        # Take last timestep's output
        last_out = lstm_out[:, -1, :]
        
        # Predict next power
        pred_scaled = self.fc(last_out)
        
        return pred_scaled.squeeze(-1)

# ============================================================================
# CSV Parsing Functions
# ============================================================================
def clean_column_names(df):
    """Clean up pandas column names by removing quotes and extra spaces."""
    new_columns = []
    for col in df.columns:
        # Remove quotes
        col = col.replace('"', '')
        # Remove trailing commas and spaces
        col = col.rstrip(',')
        col = col.strip()
        # Remove extra whitespace
        col = ' '.join(col.split())
        new_columns.append(col)
    df.columns = new_columns
    return df

def parse_euro_float(x):
    """Parse European decimal format (comma as decimal separator)."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float)):
        return float(x)
    # Convert string
    x_str = str(x).strip()
    # Remove quotes if present
    x_str = x_str.replace('"', '')
    # Replace comma with dot for decimal
    x_str = x_str.replace(',', '.')
    try:
        return float(x_str)
    except ValueError:
        return np.nan

def load_and_prepare_data(csv_path):
    """Load the DVCOn dataset with proper parsing."""
    
    print(f"Loading: {csv_path}")
    
    # Read CSV with pandas, handling the messy format
    # Skip the second row which seems to have extra commas
    df = pd.read_csv(csv_path, skiprows=[1], engine='python')
    
    # Clean column names
    df = clean_column_names(df)
    
    print(f"\nColumns found:")
    for i, col in enumerate(df.columns):
        print(f"  {i}: '{col}'")
    
    # Find the relevant columns
    power_col = None
    current_col = None
    voltage_col = None
    status_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if 'power' in col_lower and '[w]' in col_lower:
            power_col = col
        elif 'current' in col_lower and '[a]' in col_lower:
            current_col = col
        elif 'voltage' in col_lower and '[v]' in col_lower:
            voltage_col = col
        elif 'status' in col_lower:
            status_col = col
    
    if power_col is None:
        # Try alternative matching
        for col in df.columns:
            if 'power' in col.lower():
                power_col = col
                break
    
    if status_col is None:
        for col in df.columns:
            if 'status' in col.lower():
                status_col = col
                break
    
    print(f"\nIdentified columns:")
    print(f"  Power: {power_col}")
    print(f"  Current: {current_col}")
    print(f"  Voltage: {voltage_col}")
    print(f"  Status: {status_col}")
    
    if power_col is None or status_col is None:
        raise ValueError(f"Could not find required columns. Power: {power_col}, Status: {status_col}")
    
    # Parse numeric columns
    df['Power_raw'] = df[power_col].apply(parse_euro_float)
    if current_col:
        df['Current_raw'] = df[current_col].apply(parse_euro_float)
    if voltage_col:
        df['Voltage_raw'] = df[voltage_col].apply(parse_euro_float)
    
    # Clean status strings
    df['State'] = df[status_col].astype(str).str.strip()
    df['State'] = df['State'].str.replace('"', '')
    # Remove Bluetooth suffix for consistency
    df['State'] = df['State'].str.replace(' Bluetooth', '', regex=False)
    # Remove trailing commas
    df['State'] = df['State'].str.rstrip(',')
    
    # Remove any rows with NaN power
    df = df.dropna(subset=['Power_raw'])
    
    # Filter out rows where power is 0 or unrealistic (optional)
    df = df[df['Power_raw'] > 0.01]
    
    print(f"\nLoaded {len(df)} valid rows")
    print(f"Power range: {df['Power_raw'].min():.4f} - {df['Power_raw'].max():.4f} W")
    print(f"Unique states: {df['State'].unique().tolist()}")
    
    # Print state distribution
    print("\nState distribution:")
    for state, count in df['State'].value_counts().items():
        print(f"  {state}: {count} ({count/len(df)*100:.1f}%)")
    
    return df

def create_sequences(df, state_encoder, seq_len, power_scaler=None):
    """Create sliding window sequences for LSTM training."""
    
    # Get arrays
    state_ids = state_encoder.transform(df['State'].values)
    power_raw = df['Power_raw'].values
    
    # Scale power if scaler provided, else compute
    if power_scaler is None:
        power_scaler = StandardScaler()
        power_scaled = power_scaler.fit_transform(power_raw.reshape(-1, 1)).flatten()
    else:
        power_scaled = power_scaler.transform(power_raw.reshape(-1, 1)).flatten()
    
    # Create sliding windows
    state_sequences = []
    power_sequences = []
    targets = []
    state_labels = []  # Store the state for each target
    
    for i in range(len(df) - seq_len):
        state_seq = state_ids[i:i+seq_len]
        power_seq = power_scaled[i:i+seq_len]
        target = power_scaled[i+seq_len]
        # The state for the target is the state at the next timestep
        target_state = state_ids[i+seq_len]
        
        state_sequences.append(state_seq)
        power_sequences.append(power_seq)
        targets.append(target)
        state_labels.append(target_state)
    
    print(f"\nCreated {len(state_sequences)} sequences of length {seq_len}")
    
    return (np.array(state_sequences), 
            np.array(power_sequences), 
            np.array(targets),
            np.array(state_labels),
            power_scaler)

# ============================================================================
# Training Functions
# ============================================================================
def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    
    for batch in dataloader:
        if len(batch) == 4:
            state_seq, power_seq, target, _ = batch
        else:
            state_seq, power_seq, target = batch
            
        state_seq = state_seq.to(device)
        power_seq = power_seq.to(device)
        target = target.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        prediction = model(state_seq, power_seq)
        loss = criterion(prediction, target)
        
        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 4:
                state_seq, power_seq, target, _ = batch
            else:
                state_seq, power_seq, target = batch
                
            state_seq = state_seq.to(device)
            power_seq = power_seq.to(device)
            target = target.to(device)
            
            prediction = model(state_seq, power_seq)
            loss = criterion(prediction, target)
            
            total_loss += loss.item()
    
    return total_loss / len(dataloader)

# ============================================================================
# Main
# ============================================================================
def main():
    print("=" * 60)
    print("LSTM Power Predictor Training (DVCOn Dataset)")
    print("=" * 60)
    
    # Load data
    csv_path = "/home/andrei28/FDL2026/datasets/DVCOn_challenge_dataset.csv"
    df = load_and_prepare_data(csv_path)
    
    # Encode states
    state_encoder = LabelEncoder()
    state_ids = state_encoder.fit_transform(df['State'].values)
    num_states = len(state_encoder.classes_)
    
    print(f"\nNumber of states: {num_states}")
    print("State mapping:")
    for i, state in enumerate(state_encoder.classes_):
        print(f"  {i}: '{state}'")
    
    # Create sequences
    state_sequences, power_sequences, targets, target_states, power_scaler = create_sequences(
        df, state_encoder, SEQ_LEN
    )
    
    print(f"\nPower stats for scaling:")
    print(f"  Mean: {power_scaler.mean_[0]:.6f} W")
    print(f"  Std:  {power_scaler.scale_[0]:.6f} W")
    
    # Train/val/test split (temporal order preserved)
    n = len(state_sequences)
    test_start = int(n * (1 - TEST_SPLIT))
    val_start = int(n * (1 - TEST_SPLIT - VAL_SPLIT))
    
    # Split data
    train_state = state_sequences[:val_start]
    train_power = power_sequences[:val_start]
    train_target = targets[:val_start]
    train_states = target_states[:val_start]
    
    val_state = state_sequences[val_start:test_start]
    val_power = power_sequences[val_start:test_start]
    val_target = targets[val_start:test_start]
    val_states = target_states[val_start:test_start]
    
    test_state = state_sequences[test_start:]
    test_power = power_sequences[test_start:]
    test_target = targets[test_start:]
    test_states = target_states[test_start:]
    
    print(f"\nSplit sizes:")
    print(f"  Train: {len(train_target)}")
    print(f"  Val:   {len(val_target)}")
    print(f"  Test:  {len(test_target)}")
    
    # Print state distribution in training set
    print("\nTraining set state distribution:")
    unique, counts = np.unique(train_states, return_counts=True)
    for state_idx, count in zip(unique, counts):
        print(f"  {state_encoder.classes_[state_idx]}: {count} ({count/len(train_states)*100:.1f}%)")
    
    # Handle class imbalance with weighted sampler
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_states),
        y=train_states
    )
    sample_weights = class_weights[train_states]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    # Create datasets
    train_dataset = PowerTimeSeriesDataset(train_state, train_power, train_target, train_states)
    val_dataset = PowerTimeSeriesDataset(val_state, val_power, val_target, val_states)
    test_dataset = PowerTimeSeriesDataset(test_state, test_power, test_target)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Create model
    model = PowerLSTM(
        num_states=num_states,
        embed_dim=EMBED_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=0.2
    ).to(device)
    
    print(f"\nModel configuration:")
    print(f"  num_states: {num_states}")
    print(f"  embed_dim: {EMBED_DIM}")
    print(f"  hidden_size: {HIDDEN_SIZE}")
    print(f"  num_layers: {NUM_LAYERS}")
    print(f"  total params: {sum(p.numel() for p in model.parameters())}")
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )
    
    # Training loop
    print("\n" + "=" * 60)
    print("Training")
    print("=" * 60)
    
    best_val_loss = float('inf')
    best_model_state = None
    
    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}/{EPOCHS} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
    
    print(f"\nBest validation loss: {best_val_loss:.6f}")
    
    # Load best model
    model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
    
    # Evaluate on test set
    test_loss = evaluate(model, test_loader, criterion, device)
    print(f"Test loss (scaled): {test_loss:.6f}")
    print(f"Test RMSE (scaled): {np.sqrt(test_loss):.6f}")
    
    # Calculate original-scale metrics
    model.eval()
    predictions_scaled = []
    targets_scaled = []
    test_states_list = []
    
    with torch.no_grad():
        for batch in test_loader:
            if len(batch) == 3:
                state_seq, power_seq, target = batch
            else:
                state_seq, power_seq, target, _ = batch
                
            state_seq = state_seq.to(device)
            power_seq = power_seq.to(device)
            
            pred = model(state_seq, power_seq)
            predictions_scaled.extend(pred.cpu().numpy())
            targets_scaled.extend(target.numpy())
    
    # Inverse transform to original scale
    predictions_orig = power_scaler.inverse_transform(
        np.array(predictions_scaled).reshape(-1, 1)
    ).flatten()
    targets_orig = power_scaler.inverse_transform(
        np.array(targets_scaled).reshape(-1, 1)
    ).flatten()
    
    # Metrics
    mae = np.mean(np.abs(predictions_orig - targets_orig))
    rmse = np.sqrt(np.mean((predictions_orig - targets_orig)**2))
    
    # Avoid division by zero in MAPE
    nonzero_mask = targets_orig > 0.01
    if np.any(nonzero_mask):
        mape = np.mean(np.abs((predictions_orig[nonzero_mask] - targets_orig[nonzero_mask]) 
                              / targets_orig[nonzero_mask])) * 100
    else:
        mape = float('nan')
    
    print(f"\n{'='*60}")
    print("TEST SET METRICS (original scale)")
    print(f"{'='*60}")
    print(f"  MAE:  {mae:.6f} W")
    print(f"  RMSE: {rmse:.6f} W")
    print(f"  MAPE: {mape:.2f}%" if not np.isnan(mape) else "  MAPE: N/A")
    print(f"  Target mean: {power_scaler.mean_[0]:.6f} W")
    print(f"  Target std:  {power_scaler.scale_[0]:.6f} W")
    
    # ========================================================================
    # Export to ONNX
    # ========================================================================
    print("\n" + "=" * 60)
    print("Exporting to ONNX")
    print("=" * 60)
    
    # Move model to CPU for export
    model_cpu = PowerLSTM(
        num_states=num_states,
        embed_dim=EMBED_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS
    )
    model_cpu.load_state_dict({k: v.cpu() for k, v in best_model_state.items()})
    model_cpu.eval()
    
    # Create dummy inputs for tracing
    dummy_state_ids = torch.randint(0, num_states, (1, SEQ_LEN), dtype=torch.long)
    dummy_power = torch.randn(1, SEQ_LEN)
    
    # Export to ONNX
    onnx_path = os.path.join(OUTPUT_DIR, "power_lstm.onnx")
    
    torch.onnx.export(
        model_cpu,
        (dummy_state_ids, dummy_power),
        onnx_path,
        input_names=['state_ids', 'powers'],
        output_names=['pred_power'],
        dynamic_axes={
            'state_ids': {0: 'batch_size'},
            'powers': {0: 'batch_size'},
            'pred_power': {0: 'batch_size'}
        },
        opset_version=11,
        do_constant_folding=True
    )
    
    print(f"ONNX model saved to: {onnx_path}")
    
    # ========================================================================
    # Save artifacts for C++ side
    # ========================================================================
    # Save state encoder
    state_names_path = os.path.join(OUTPUT_DIR, "state_names.txt")
    with open(state_names_path, 'w') as f:
        for name in state_encoder.classes_:
            f.write(f"{name}\n")
    print(f"State names saved to: {state_names_path}")
    
    # Save scaler parameters
    with open(os.path.join(OUTPUT_DIR, "power_mean.txt"), 'w') as f:
        f.write(str(power_scaler.mean_[0]))
    with open(os.path.join(OUTPUT_DIR, "power_std.txt"), 'w') as f:
        f.write(str(power_scaler.scale_[0]))
    
    # Save hyperparameters
    with open(os.path.join(OUTPUT_DIR, "model_config.txt"), 'w') as f:
        f.write(f"seq_len={SEQ_LEN}\n")
        f.write(f"hidden_size={HIDDEN_SIZE}\n")
        f.write(f"num_layers={NUM_LAYERS}\n")
        f.write(f"num_states={num_states}\n")
        f.write(f"embed_dim={EMBED_DIM}\n")
        f.write(f"power_mean={power_scaler.mean_[0]}\n")
        f.write(f"power_std={power_scaler.scale_[0]}\n")
    
    # Save model in PyTorch format
    torch.save({
        'model_state_dict': best_model_state,
        'state_encoder_classes': list(state_encoder.classes_),
        'power_scaler_mean': power_scaler.mean_[0],
        'power_scaler_std': power_scaler.scale_[0],
        'config': {
            'seq_len': SEQ_LEN,
            'hidden_size': HIDDEN_SIZE,
            'num_layers': NUM_LAYERS,
            'num_states': num_states,
            'embed_dim': EMBED_DIM
        }
    }, os.path.join(OUTPUT_DIR, "power_lstm.pth"))
    
    # Save a sample of predictions for verification
    results_df = pd.DataFrame({
        'actual': targets_orig,
        'predicted': predictions_orig,
        'error': np.abs(predictions_orig - targets_orig)
    })
    results_df.to_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False)
    print(f"Test predictions saved to: {os.path.join(OUTPUT_DIR, 'test_predictions.csv')}")
    
    print("\n" + "=" * 60)
    print("All artifacts saved successfully!")
    print("=" * 60)
    print("\nFor C++ integration with ONNXPowerEngine:")
    print(f"  - ONNX model: {onnx_path}")
    print(f"  - States: {state_names_path}")
    print(f"  - power_mean = {power_scaler.mean_[0]:.6f}")
    print(f"  - power_std  = {power_scaler.scale_[0]:.6f}")
    print(f"  - seq_len    = {SEQ_LEN}")

if __name__ == "__main__":
    main()