import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import seaborn as sns

# ============================================================
# CONFIGURATION
# ============================================================

# Input dataset path
DATASET_PATH = '/home/andrei28/FDL2026/datasets/Tetuan City power consumption.csv'

# Output directory
OUTPUT_DIR = 'preprocessing_phase_output'

# Create output directory if it does not exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("STARTING DATA PREPROCESSING PIPELINE")
print("=" * 70)

# ============================================================
# STEP 1 - LOAD DATA
# ============================================================

print("\n[STEP 1] Loading dataset...")

# We skip the first row because:
# - the dataset may contain a malformed header
# - we manually define the column names later
try:
    df = pd.read_csv(
        DATASET_PATH,
        skiprows=1,
        header=None
    )

    print("✅ Dataset loaded successfully")

except Exception as e:
    print("❌ ERROR while loading dataset")
    print(e)
    raise

# Print dataset shape
print(f"\nDataset shape: {df.shape}")
print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")

# Display first rows
print("\nPreview of raw dataset:")
print(df.head(5))

# ============================================================
# STEP 2 - ASSIGN COLUMN NAMES
# ============================================================

print("\n[STEP 2] Assigning column names...")

# Dataset columns explanation:
#
# 0 -> timestamp
# 1 -> outdoor temperature
# 2 -> humidity
# 3 -> wind speed
# 4 -> solar radiation
# 5 -> rainfall / diffuse flow
# 6 -> power zone 1
# 7 -> power zone 2
# 8 -> power zone 3

df.columns = [
    'timestamp',
    'temp_outdoor',
    'humidity',
    'wind_speed',
    'solar_rad',
    'rainfall',
    'zone1_power',
    'zone2_power',
    'zone3_power'
]

print("Column names assigned")
print(df.columns.tolist())

# ============================================================
# STEP 3 - TIMESTAMP PARSING
# ============================================================

print("\n[STEP 3] Parsing timestamps...")

# We define a robust parser because datasets sometimes contain inconsistent date formats.

def parse_timestamp(ts):

    # Debug print for problematic values
    # Uncomment if needed:
    # print(f"Parsing timestamp: {ts}")

    try:
        # Example:
        # 1/1/2017 0:00
        return pd.to_datetime(ts, format='%m/%d/%Y %H:%M')

    except Exception:

        try:
            # Alternative European format
            return pd.to_datetime(ts, format='%d/%m/%Y %H:%M')

        except Exception:

            try:
                # Generic fallback parser
                return pd.to_datetime(ts)

            except Exception as e:
                print(f"Failed to parse timestamp: {ts}")
                print(e)
                return pd.NaT

# Apply parsing
df['timestamp'] = df['timestamp'].apply(parse_timestamp)

# Check parsing results
invalid_timestamps = df['timestamp'].isna().sum()

print(f"Invalid timestamps found: {invalid_timestamps}")

# ============================================================
# STEP 4 - CONVERT NUMERIC COLUMNS
# ============================================================

print("\n[STEP 4] Converting numeric columns...")

numeric_cols = [
    'temp_outdoor',
    'humidity',
    'wind_speed',
    'solar_rad',
    'rainfall',
    'zone1_power',
    'zone2_power',
    'zone3_power'
]

for col in numeric_cols:

    print(f"\nConverting column: {col}")

    # Count invalid values BEFORE conversion
    before_invalid = df[col].isna().sum()

    # Convert values
    df[col] = pd.to_numeric(df[col], errors='coerce')

    # Count invalid values AFTER conversion
    after_invalid = df[col].isna().sum()

    new_invalid = after_invalid - before_invalid

    print(f"  Invalid values introduced: {new_invalid}")
    print(f"  Min value: {df[col].min()}")
    print(f"  Max value: {df[col].max()}")

# ============================================================
# STEP 5 - REMOVE INVALID ROWS
# ============================================================

print("\n[STEP 5] Removing invalid rows...")

initial_len = len(df)

# Remove rows containing NaN
df = df.dropna()

removed_rows = initial_len - len(df)

print(f"Rows removed: {removed_rows}")
print(f"Remaining rows: {len(df)}")

# ============================================================
# STEP 6 - BASIC DATASET INFORMATION
# ============================================================

print("\n[STEP 6] Dataset summary")

print(f"""
Dataset Information
-------------------
Samples       : {len(df)}
Date Start    : {df['timestamp'].min()}
Date End      : {df['timestamp'].max()}
""")

# Print power ranges
for zone in ['zone1_power', 'zone2_power', 'zone3_power']:

    print(f"{zone}:")
    print(f"  Min  : {df[zone].min():.2f}")
    print(f"  Mean : {df[zone].mean():.2f}")
    print(f"  Max  : {df[zone].max():.2f}")

# ============================================================
# STEP 7 - FEATURE ENGINEERING
# ============================================================

print("\n[STEP 7] Creating time-based features...")

# Extract temporal information
df['hour'] = df['timestamp'].dt.hour
df['day_of_week'] = df['timestamp'].dt.dayofweek
df['month'] = df['timestamp'].dt.month
df['day_of_year'] = df['timestamp'].dt.dayofyear

# Weekend flag
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

print("✅ Basic temporal features created")

# ============================================================
# STEP 8 - CYCLICAL ENCODING
# ============================================================

print("\n[STEP 8] Creating cyclical features...")

# WHY cyclical encoding?
#
# Example:
# Hour 23 and Hour 0 are close in reality,
# but numerically they look far apart.
#
# Sin/Cos encoding preserves cyclic behavior.

df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

print("✅ Cyclical encoding completed")

# ============================================================
# STEP 9 - TOTAL POWER
# ============================================================

print("\n[STEP 9] Computing total power consumption...")

df['total_power'] = (
    df['zone1_power'] +
    df['zone2_power'] +
    df['zone3_power']
)

print("✅ Total power column added")

# ============================================================
# STEP 10 - STATISTICS
# ============================================================

print("\n[STEP 10] Statistical summary")

stats_cols = numeric_cols + ['total_power']

print(df[stats_cols].describe())

# ============================================================
# STEP 11 - VISUALIZATION
# ============================================================

print("\n[STEP 11] Creating visualizations...")

# Large figure
fig = plt.figure(figsize=(18, 12))

# ------------------------------------------------------------
# PLOT 1 - Time Series
# ------------------------------------------------------------

print("Creating plot 1/9 -> Time series")

ax1 = plt.subplot(3, 3, 1)

sample_size = min(500, len(df))

ax1.plot(
    df['timestamp'][:sample_size],
    df['zone1_power'][:sample_size],
    label='Zone 1',
    alpha=0.7
)

ax1.plot(
    df['timestamp'][:sample_size],
    df['zone2_power'][:sample_size],
    label='Zone 2',
    alpha=0.7
)

ax1.plot(
    df['timestamp'][:sample_size],
    df['zone3_power'][:sample_size],
    label='Zone 3',
    alpha=0.7
)

ax1.set_title('Power Consumption Over Time')
ax1.legend()
ax1.grid(True)

# ------------------------------------------------------------
# Continue remaining plots...
# ------------------------------------------------------------

print("Creating remaining plots...")

# (keep your existing plotting code here)

# ============================================================
# STEP 12 - SAVE FIGURE
# ============================================================

print("\n[STEP 12] Saving visualization...")

plot_path = os.path.join(OUTPUT_DIR, 'data_analysis.png')

plt.tight_layout()

try:
    plt.savefig(
        plot_path,
        dpi=150,
        bbox_inches='tight'
    )

    print(f"✅ Figure saved to: {plot_path}")

except Exception as e:
    print("❌ Failed to save figure")
    print(e)

# ============================================================
# STEP 13 - SAVE CLEANED DATA
# ============================================================

print("\n[STEP 13] Saving cleaned dataset...")

cleaned_path = os.path.join(
    OUTPUT_DIR,
    'cleaned_power_data.csv'
)

try:

    df.to_csv(cleaned_path, index=False)

    print(f"✅ Cleaned dataset saved to: {cleaned_path}")

except Exception as e:

    print("❌ Failed to save cleaned dataset")
    print(e)

# ============================================================
# STEP 14 - INSIGHTS
# ============================================================

print("\n" + "=" * 70)
print("KEY INSIGHTS")
print("=" * 70)

# Peak hour analysis
peak_hour = (
    df.groupby('hour')['zone1_power']
    .mean()
    .idxmax()
)

peak_value = (
    df[df['hour'] == peak_hour]['zone1_power']
    .mean()
)

print(f"""
Peak Consumption Analysis
-------------------------
Peak Hour        : {peak_hour}:00
Average Peak Load: {peak_value:.2f} W
""")

# Weekend vs weekday
weekend_avg = df[df['is_weekend'] == 1]['zone1_power'].mean()
weekday_avg = df[df['is_weekend'] == 0]['zone1_power'].mean()

difference = weekday_avg - weekend_avg

print(f"""
Weekend vs Weekday
------------------
Weekend Average : {weekend_avg:.2f} W
Weekday Average : {weekday_avg:.2f} W
Difference      : {difference:.2f} W
""")

# ============================================================
# STEP 15 - SAVE NORMALIZATION PARAMETERS
# ============================================================

print("\n[STEP 15] Saving normalization parameters...")

norm_params = pd.DataFrame({
    'feature': stats_cols,
    'mean': [df[col].mean() for col in stats_cols],
    'std': [df[col].std() for col in stats_cols]
})

norm_path = os.path.join(
    OUTPUT_DIR,
    'normalization_params.csv'
)

try:

    norm_params.to_csv(norm_path, index=False)

    print(f"✅ Normalization parameters saved to: {norm_path}")

except Exception as e:

    print("❌ Failed to save normalization parameters")
    print(e)

# ============================================================
# FINAL DEBUG SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL DEBUG SUMMARY")
print("=" * 70)

print(f"""
Final dataset shape: {df.shape}

Columns:
{df.columns.tolist()}

Missing values:
{df.isna().sum()}

Memory usage:
{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB
""")

print("✅ PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 70)