# Online ML Models — Integration Guide

Four hand-written, dependency-free online learning models for the Tetuan power
signal, designed to drop into the existing SystemC-AMS framework alongside the
ARX-RLS and RFF-RLS estimators.

All four follow the same contract as your existing online predictors: they
implement `IPredictor` plus an `update(double)` method, learn from every sample
as it streams in, and need **no ONNX, no offline training, no artifacts** beyond
`test_set.csv`.

---

## The four models

| # | Model | Header | Cost / tick | What it's good at |
|---|-------|--------|-------------|-------------------|
| 1 | **NLMS-ARX** | `nlms_arx_predictor.h` | O(d) | Lightest baseline; stable, scale-invariant LMS on ARX regressors |
| 2 | **EW-RLS-ARX** | `ewrls_arx_predictor.h` | O(d²) | Fast convergence + forgetting factor tracks seasonal drift |
| 3 | **Hedge-Ensemble** | `hedge_ensemble_predictor.h` | O(K) | Combines persistence / daily / weekly / trend / hour-mean experts; handles regime changes |
| 4 | **GHMM-Regime** | `ghmm_regime_predictor.h` | O(S²+S·d) | Gaussian HMM regime switching, one linear expert per latent state |

Shared helper: `online_stats.h` (online Welford mean/variance for on-the-fly
normalisation).

`d = na + nu + 1` (AR lags + 11 exogenous features + bias) ≈ 16.
`K = 5` experts, `S = 3` states by default.

### Offline sanity check (synthetic Tetuan-like stream, 8000 samples)

Evaluated on the second half after online warm-up:

| Model | R² | RMSE | MAE |
|-------|-----|------|-----|
| NLMS-ARX | 0.9986 | 363 | 288 |
| EW-RLS-ARX | 0.9988 | 337 | 265 |
| Hedge-Ensemble | 0.9968 | 553 | 451 |
| GHMM-Regime | 0.9987 | 358 | 285 |

These numbers are on synthetic data (real Tetuan files weren't available here);
they confirm each model **learns and converges**, not the final accuracy you'll
see on the real set. Re-run `src/validate_offline.cpp` against real data to get
real numbers.

---

## Design: how these match the existing framework

Every model is **autoregressive** — the key insight from the RF work (R² 0.49 →
0.97 came from target lags). Since the estimator passes `ground_truth` only into
`update()`, each predictor **buffers past targets internally** and uses them as
regressors on the next tick:

```
phi(t) = [ y(t-1) .. y(t-na),  u_1(t) .. u_11(t),  bias ]
```

All inputs and the target are **normalised online** with `RunningScalar` /
`RunningVector` — there is no offline scaler, because there is no offline phase.

### The per-tick contract (identical to ARX/RFF estimators)

```
1. push(features)        slide history, update normaliser, rebuild phi
2. ready()?              false during warm-up → emit zeros, ready=false, skip update
3. predict()             y_hat from current parameters, denormalised to Watts
4. update(ground_truth)  online parameter update (skipped during warm-up)
```

!!! note "Robust warm-up"
    Each `update()` only applies its parameter step once `ready()` is true, but
    always folds the observation into history/normaliser. This makes the models
    safe even if a caller invokes `update()` during warm-up — without this guard
    NLMS and the GHMM diverge because the z-score is computed against an
    unsettled scaler.

---

## Files

```
include/
├── online_stats.h               shared online mean/variance (Welford)
├── nlms_arx_predictor.h         model 1
├── ewrls_arx_predictor.h        model 2
├── hedge_ensemble_predictor.h   model 3
├── ghmm_regime_predictor.h      model 4
└── online_estimator_tdf.h       ONE generic TDF module for all four

src/
├── main_online.cpp              example sc_main (select backend via MODEL macro)
└── validate_offline.cpp         standalone learning check (no SystemC needed)
```

The generic `OnlineEstimatorTDF<Predictor>` replaces the need for four separate
`*_estimator_tdf.h` files. Its port contract is byte-for-byte identical to
`ARX_Estimator_TDF` and `RFF_Estimator_TDF`, so **`Sink_TDF` needs no changes**.

---

## Integration steps

### 1. Copy the headers

```bash
cp include/online_stats.h           <project>/include/
cp include/nlms_arx_predictor.h     <project>/include/
cp include/ewrls_arx_predictor.h    <project>/include/
cp include/hedge_ensemble_predictor.h <project>/include/
cp include/ghmm_regime_predictor.h  <project>/include/
cp include/online_estimator_tdf.h   <project>/include/
```

These depend only on your existing `base_predictor.h` and `feature_vector.h`.

### 2. Wire one into sc_main

The generic estimator is a template, so you instantiate it with the predictor
you want:

```cpp
#include "online_estimator_tdf.h"
#include "ewrls_arx_predictor.h"

using Predictor = EWRLSARXPredictor;
auto predictor = std::unique_ptr<Predictor>(
    new Predictor(rfsim::kNumFeatures, /*na*/4, /*lambda*/0.999,
                  /*delta*/1e-2, /*norm_warmup*/16));

OnlineEstimatorTDF<Predictor> estimator("estimator", std::move(predictor), 600.0);
```

Then wire `estimator` exactly as you wire `ARX_Estimator_TDF` — same seven ports.
See `src/main_online.cpp` for the full wiring, with all four backends selectable
via the `MODEL` macro.

### 3. Build (no ONNX needed)

```bash
g++ -std=c++14 -O2 \
    -I${SYSTEMC_HOME}/include -I${SYSTEMC_AMS_HOME}/include -Iinclude \
    src/main_online.cpp \
    -L${SYSTEMC_HOME}/lib-linux64     -lsystemc \
    -L${SYSTEMC_AMS_HOME}/lib-linux64 -lsystemc-ams \
    -o build/online_sim

./build/online_sim path/to/test_set.csv
```

Note the absence of `-lonnxruntime`: online models carry no inference graph.

---

## Tuning for real Tetuan data

| Model | Key knob | Effect |
|-------|----------|--------|
| NLMS-ARX | `mu` (0–2) | Higher = faster but less stable. Start 0.5. |
| NLMS-ARX | `na` | More AR lags = more memory. 4 is a good start. |
| EW-RLS-ARX | `lambda` | 1.0 = no forgetting; 0.999 ≈ ~1000-tick memory; 0.99 tracks fast drift |
| EW-RLS-ARX | `delta` | Smaller = more aggressive initial adaptation |
| Hedge | `eta` | Higher = weights swing faster to the current best expert |
| Hedge | `daily_lag`/`weekly_lag` | **Must match your sampling**: 144 / 1008 for 10-min data |
| GHMM | `num_states` | More regimes = more flexibility, more warm-up. 3–4 for Tetuan. |
| GHMM | `mu_step` | Per-state NLMS rate |

!!! warning "Seasonal lags depend on sampling rate"
    The Hedge ensemble's daily/weekly experts assume **144 ticks/day** (10-min
    Tetuan sampling). If you resample, recompute: `daily = 86400 / period_sec`,
    `weekly = 7 × daily`.

!!! warning "Feature index assumptions"
    The Hedge ensemble recovers hour-of-day from `hour_sin` (index 5) and
    `hour_cos` (index 6) per `feature_vector.h`. If you reorder features, pass
    the correct indices to the constructor.

---

## Choosing a model

- **Start with EW-RLS-ARX.** Best accuracy/robustness trade-off, converges in a
  few hundred ticks, the forgetting factor handles Tetuan's seasonal drift.
- **Use NLMS-ARX** if you want the absolute lightest footprint (no d×d matrix)
  or are memory-constrained on the target.
- **Use Hedge-Ensemble** when interpretability matters — you can read off which
  expert (persistence vs daily vs weekly) currently dominates via `weights()`.
- **Use GHMM-Regime** for the richest model: it explicitly captures regime
  switching and exposes the current regime belief via `belief()`. Costs more
  warm-up and tuning.

---

## Known weaknesses

- **Synthetic validation only here.** Numbers above are on a synthetic stream;
  validate on real Tetuan data before drawing conclusions.
- **Warm-up discards early samples.** During warm-up the estimator emits zeros
  with `ready=false`; your sink should exclude these from metrics (as the ARX/RFF
  estimators already do).
- **Hedge seasonal experts need long history.** The weekly expert needs 1008
  past samples before it contributes meaningfully; until then it falls back to
  the most recent value.
- **GHMM is an online filtering approximation** of Baum-Welch (no backward pass,
  no full EM). It trades statistical optimality for O(S²) per-tick cost.
- **No multi-step forecasting.** All four predict one step ahead, like the rest
  of the framework.
- **Online normalisation is non-stationary.** Because the scaler keeps updating,
  a model's effective target frame drifts slowly. The forgetting factor (EW-RLS)
  and adaptive experts (Hedge/GHMM) absorb this; pure NLMS is the most exposed.