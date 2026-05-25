# SystemC-AMS Power Estimation Pipeline

An end-to-end research pipeline that trains interchangeable ML models on historical
power consumption data and deploys them inside a **SystemC-AMS Timed Dataflow (TDF)**
simulation via ONNX — enabling power estimation to run in lockstep with a
cycle/time-accurate virtual hardware platform.

---

## What This Is

Standard ML power models run offline: train, evaluate, report. This pipeline goes
further — the trained model becomes a **SystemC-AMS module**. One ONNX inference
fires every TDF tick (600 s = one Tetuan sampling interval), the result is available
as a TDF signal, and the standard AMS metric infrastructure accumulates MAE/RMSE/R²
in real time.

The payoff: power estimation is **co-simulated** alongside the rest of the virtual
platform (QEMU, FMUs, RTL models) through the FMI 3.0 co-simulation protocol. This
is the VHIL (Virtual Hardware-in-the-Loop) paradigm.

---

## Three Stages

```mermaid
flowchart LR
    A["Stage 0\nPreprocessing\n00_preprocessing_data/"] -->|cleaned_power_data.csv| B["Stage 1\nTraining\n01_offline_phase/"]
    B -->|ONNX + artifacts| C["Stage 3\nDeployment\n03_embed_into_SystemC_AMS/"]
    C -->|predictions.csv + metrics| D["📊 Results"]
```

| Stage | Input | Output | Language |
|-------|-------|--------|----------|
| **0 — Preprocessing** | Raw vendor CSV | Cleaned, feature-rich CSV | Python |
| **1 — Training** | Cleaned CSV | ONNX model + norm params + test set | Python |
| **3 — Deployment** | ONNX + artifacts | TDF simulation + metrics | C++ / SystemC-AMS |

Stage 2 is intentionally absent in the directory numbering — reserved for a future
hardware synthesis or RTL co-simulation stage.

---

## Quick Start

```bash
# Stage 0 — preprocess Tetuan dataset
cd 00_preprocessing_data/Tetuan_Dataset/
python main.py

# Stage 1 — train XGBoost
cd ../../01_offline_phase/train_model/Tetuan_Dataset/
python main.py --config config_xgb.json

# Stage 3 — run SystemC-AMS simulation
cd ../../../03_embed_into_SystemC_AMS/
./build.sh
./build/ml_sim --config sim_xgb.json
```

---

## Results (XGBoost, Tetuan test set)

| Metric | Value |
|--------|-------|
| R² | **0.9845** |
| RMSE | **755 W** |
| MAE | **536 W** |
| P95 abs error | 1616 W |
| Samples > 2000 W error | 154 (2.0 %) |
| Wall clock (7855 inferences) | 0.07 s (~9 µs/inference) |

The C++ SystemC-AMS metrics are **numerically identical** to the Python training
metrics — validating the full export → normalise → infer → denormalise chain.

---

## Key Design Principles

**Config-driven.** Dataset specifics live in JSON. The code is dataset-agnostic.
A minimal config is three lines; everything else auto-detects or uses sensible defaults.

**Model-agnostic interfaces.** `BaseModel` defines six methods. Adding a new model
touches one new file and one registration line — not the shared infrastructure.

**Contracts between stages.** Each stage produces artifacts in a documented format
enforced by 23 runtime validation checks in the C++ deployment side.

**SystemC-free inference core.** `ONNXPredictor` and `RunningMetrics` have no
SystemC dependency — they can be unit-tested standalone. TDF modules merely own them.

---

## Repo & Dependencies

| Dependency | Version | Purpose |
|------------|---------|---------|
| SystemC | 2.3.3 / 2.3.4 | Discrete-event simulation kernel |
| SystemC-AMS | 2.4.0 | TDF / ELN / LSF extensions |
| ONNX Runtime | 1.20.0 | C++ inference engine |
| PyTorch | ≥2.0 | LSTM training |
| scikit-learn | any | RF training + StandardScaler |
| XGBoost | any | XGBoost training |
| onnxmltools | any | XGBoost → ONNX conversion |
| pandas / numpy | any | Data pipeline |