# Non-ARX Online Estimators — Integration Guide

Four online learning models that learn a **direct, non-linear map from the 11
exogenous features to the target** — with **no autoregressive structure**. None
of them use past target values `y(t-1)…y(t-na)` as regressors. This is the key
difference from the ARX family (NLMS-ARX, EW-RLS-ARX, etc.).

All four implement `IPredictor` + `update(double)`, learn online from the
stream, need **no ONNX and no offline training**, and drop into the existing
`OnlineEstimatorTDF<Predictor>` module unchanged.

---

## The four models

| # | Model | Header | Family | Cost / tick | Notes |
|---|-------|--------|--------|-------------|-------|
| 1 | **KRLS-ALD** | `krls_ald_predictor.h` | Kernel method | O(m²) | Kernel RLS with sparse dictionary (ALD); RBF kernel on features |
| 2 | **Online-GBT** | `online_gbt_predictor.h` | Tree ensemble | O(T) | Streaming gradient-boosted stumps; captures threshold effects |
| 3 | **EKF-MLP** | `ekf_mlp_predictor.h` | Neural net | O(W²) | 1-hidden-layer tanh MLP trained by Extended Kalman Filter |
| 4 | **Online-GP** | `online_gp_predictor.h` | Gaussian Process | O(W²)–O(W³) | Sliding-window GP; also returns predictive variance |

`m` = kernel dictionary size (≤ 60), `T` = stumps (≈ 30), `W` = MLP weight count
(≈ 105) / GP window (≈ 80–100).

### Offline sanity check (synthetic Tetuan-like stream, 8000 samples)

Evaluated on the second half. The synthetic signal deliberately contains an
autoregressive component these models *cannot* see (they have no lag inputs),
so this is a lower bound on what they'll do when the exogenous features carry
most of the signal — as they do on real Tetuan data.

| Model | R² | RMSE | MAE |
|-------|-----|------|-----|
| EKF-MLP | 0.9987 | 349 | 276 |
| Online-GP | 0.9980 | 438 | 335 |
| Online-GBT | 0.9765 | 1504 | 1337 |
| KRLS-ALD | 0.9615 | 1924 | 1417 |

!!! note "Why lower than the ARX models on synthetic data"
    The synthetic target includes `0.3·(y(t-1)−mean)` — pure autoregression.
    Non-ARX models can't model that term by construction, so they leave it as
    residual. On real Tetuan, where temperature / hour / season explain most of
    the load, expect the gap to narrow. Re-run `validate_nonarx.cpp` on real
    data for true numbers.

---

## What "non-ARX" means here

The ARX family builds a regressor `[y(t-1)..y(t-na), u(t), bias]` and fits a
linear map. These four instead learn

```
y(t) = f( u(t) )            f non-linear, u = the 11 exogenous features only
```

- **KRLS-ALD** — `f` is a sum of RBF kernels centred on a sparse dictionary of
  past feature vectors. The dictionary grows only when a new input is
  "approximately linearly independent" of the existing ones (ALD test), so it
  stays compact.
- **Online-GBT** — `f` is a sum of depth-1 trees (stumps). Each stump splits one
  feature at a threshold; leaves are nudged online toward the boosting residual.
  Naturally captures "load jumps when temperature crosses X" effects.
- **EKF-MLP** — `f` is a genuine neural network. The Extended Kalman Filter
  treats the weights as a state and updates them with a Kalman gain, converging
  much faster than SGD and needing no learning-rate schedule.
- **Online-GP** — `f` is the posterior mean of a Gaussian Process conditioned on
  a sliding window of recent observations. Also exposes a predictive variance
  via `predictive_var()`.

All four normalise inputs and target online (shared `online_stats.h`), since
there is no offline scaler.

---

## Files

```
include/
├── online_stats.h            shared online mean/variance (already in your tree)
├── krls_ald_predictor.h      model 1
├── online_gbt_predictor.h    model 2
├── ekf_mlp_predictor.h       model 3
├── online_gp_predictor.h     model 4
└── online_estimator_tdf.h    generic TDF module (already in your tree)

src/
└── validate_nonarx.cpp       standalone learning check (no SystemC needed)
```

---

## Integration steps

### 1. Copy the headers

```bash
cp include/krls_ald_predictor.h    <project>/include/
cp include/online_gbt_predictor.h  <project>/include/
cp include/ekf_mlp_predictor.h     <project>/include/
cp include/online_gp_predictor.h   <project>/include/
# online_stats.h and online_estimator_tdf.h you already have
```

They depend only on `base_predictor.h`, `feature_vector.h`, and `online_stats.h`.

### 2. Wire one into sc_main

Identical pattern to the ARX models — the generic estimator is templated:

```cpp
#include "online_estimator_tdf.h"
#include "ekf_mlp_predictor.h"

using Predictor = EKFMLPPredictor;
auto predictor = std::unique_ptr<Predictor>(
    new Predictor(rfsim::kNumFeatures, /*hidden*/8, /*P0*/1.0,
                  /*Rmeas*/1.0, /*Qproc*/1e-5, /*norm_warmup*/16));

OnlineEstimatorTDF<Predictor> estimator("estimator", std::move(predictor), 600.0);
```

Wire the seven ports exactly as for `ARX_Estimator_TDF`. `Sink_TDF` is unchanged.

### 3. Build (no ONNX)

```bash
g++ -std=c++14 -O2 \
    -I${SYSTEMC_HOME}/include -I${SYSTEMC_AMS_HOME}/include -Iinclude \
    src/main_online.cpp \
    -L${SYSTEMC_HOME}/lib-linux64     -lsystemc \
    -L${SYSTEMC_AMS_HOME}/lib-linux64 -lsystemc-ams \
    -o build/online_sim
```

---

## Tuning for real Tetuan data

| Model | Knob | Effect |
|-------|------|--------|
| KRLS-ALD | `gamma` | RBF width; larger = more local (more dictionary atoms). Start `0.5/nu`. |
| KRLS-ALD | `nu` (ALD) | Larger = sparser dictionary, less memory, coarser fit |
| KRLS-ALD | `m_max` | Hard cap on dictionary size (oldest pruned) |
| Online-GBT | `num_stumps` | More stumps = more capacity |
| Online-GBT | `shrinkage` | Boosting step; smaller = smoother, slower |
| Online-GBT | `leaf_lr` | How fast leaves track the residual |
| EKF-MLP | `hidden` | Hidden units; 8–16 for Tetuan |
| EKF-MLP | `P0` | Larger = faster early adaptation |
| EKF-MLP | `Qproc` | Process noise; larger = tracks drift, noisier |
| Online-GP | `window` | Larger = better fit, O(W²–W³) cost. 80–150 sensible. |
| Online-GP | `gamma`, `sigma_f`, `sigma_n` | Kernel width, amplitude, noise floor |

---

## Choosing a model

- **EKF-MLP** — best accuracy here and a true non-linear function approximator;
  good default if you want one non-ARX model.
- **Online-GP** — when you want **uncertainty** alongside the prediction
  (`predictive_var()` is the GP posterior variance). Costs more as the window
  grows; keep `window` modest.
- **KRLS-ALD** — elegant kernel method with an automatically sized, bounded
  dictionary; good when you expect smooth non-linear feature→load relationships.
- **Online-GBT** — most interpretable and the lightest (O(T)); good when the
  load responds to feature *thresholds* (temperature bands, hour ranges).

---

## Known weaknesses

- **No autoregressive term by design.** These models cannot exploit short-term
  persistence in the target. If the load is strongly autoregressive at the
  sampling rate, an ARX model will beat them — pair a non-ARX model with one of
  the ARX models in an ensemble if you want both.
- **Synthetic validation only here.** Numbers above are on a synthetic stream;
  validate on real Tetuan data before drawing conclusions.
- **Online-GP refactors the window each tick.** The current implementation
  rebuilds the Cholesky on every update for clarity (O(W²–W³) for small W). For
  large windows, switch to incremental Cholesky append + downdate.
- **KRLS-ALD prune is oldest-first.** When the dictionary hits `m_max` it drops
  the oldest atom; a relevance-based prune (smallest |alpha|) would retain more
  information but costs a scan.
- **EKF-MLP covariance is dense (O(W²) memory).** Fine for small nets; do not
  scale `hidden` to hundreds of units.
- **Warm-up discards early samples.** During warm-up the estimator emits zeros
  with `ready=false`; the sink should exclude these from metrics (as ARX/RFF
  already do).
- **Online normalisation is non-stationary.** The scaler keeps updating, so the
  target frame drifts slowly; the models absorb this but it adds mild noise
  early on.