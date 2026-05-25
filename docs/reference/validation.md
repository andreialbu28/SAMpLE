# Validation Architecture

23 runtime checks across four categories. They exist because a deployed inference
pipeline fails silently — a wrong normalisation constant produces plausible-looking
but wrong numbers.

## Why not throw on first failure?

Most check groups collect all errors and report them together. This avoids the
"fix one error, get another, repeat" cycle that slows debugging.

Exception: checks on the per-tick hot path (V-ONNX-3, V-SRC-2) increment counters
rather than throwing — throwing inside a TDF `processing()` method is undefined
in SystemC-AMS.

---

## NormParams checks (V1–V8) — `norm_params.h`

Run once during `Testbench::run()` pre-simulation validation.

| ID | Condition checked |
|----|------------------|
| V1 | All three norm files are readable |
| V2 | `feature_mean.size() == feature_std.size()` |
| V3 | Both sizes == declared `n_features` |
| V4 | No zero or negative value in `feature_std` |
| V5 | No NaN or Inf in feature params |
| V6 | `target_std > 0` |
| V7 | No NaN or Inf in target params |
| V8 | Negative std check (belt-and-suspenders with V4) |

---

## ONNX checks (V-ONNX-1/2/3) — `onnx_predictor.h`

| ID | When | Condition |
|----|------|-----------|
| V-ONNX-1 | Construction | ONNX model input dim == declared `n_features` |
| V-ONNX-2 | Construction | Zero-vector dry-run produces finite, non-NaN output |
| V-ONNX-3 | Per prediction | Output within `[target_min, target_max]`; violations counted |

V-ONNX-1 catches the most common deployment error: model trained with 18 features
deployed against a 216-feature test set (or vice versa).

---

## Source/Sink checks

| ID | Module | When | Condition |
|----|--------|------|-----------|
| V-SRC-1 | `AMS_DataSource` | Post-sim | `tick_count == n_samples + 1` |
| V-SRC-2 | `AMS_DataSource` | Per tick | Sample feature count == `n_features` |
| V-SINK-1 | `Sink_TDF` | Post-sim | Counts and reports predictions exceeding error threshold |
| V-SINK-2 | `Sink_TDF` | Pre-sim | Output CSV is writable |

---

## Testbench checks (V-TB-1..8) — `testbench.h`

| ID | Phase | What it verifies |
|----|-------|-----------------|
| V-TB-1 | Pre-sim | `NormParams::load()` succeeds (runs V1–V8) |
| V-TB-2 | Pre-sim | CSV test file is openable |
| V-TB-3 | Pre-sim | ONNX file is accessible |
| V-TB-4 | Pre-sim | **First-real-sample dry-run**: actual sample 0 → finite prediction |
| V-TB-5 | Pre-sim | `feature_names.txt` count == norm line count == ONNX input dim |
| V-TB-6 | Post-sim | R² ≥ 0 (negative = worse than mean baseline) |
| V-TB-7 | Post-sim | Reports out-of-range prediction count from `ONNXPredictor` |
| V-TB-8 | Post-sim | Source tick count == n_samples + 1 |

V-TB-4 is the most useful for debugging: it runs on a real sample and prints
prediction vs ground truth before the simulation starts. If normalisation is wrong,
you see it in one line instead of after a full run.

---

## Adding a new check

1. Add the validation logic to the appropriate header.
2. Tag it with the next sequential ID (`V-XX-N`).
3. For pre/post-sim checks in `Testbench`, add to the `errors` vector and let
   `Testbench` decide whether to abort.
4. For hot-path checks (per-tick), increment a counter — never throw.