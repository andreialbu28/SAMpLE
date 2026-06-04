/******************************************************************************
 * @file    main_online.cpp
 * @brief   sc_main wiring an online predictor into the existing
 *          AMS_DataSource → OnlineEstimatorTDF<P> → Sink_TDF pipeline.
 *
 * Select the backend at compile time with -DMODEL=N (default: 1).
 *
 *   MODEL  Class                  Header                    Cost/tick
 *   ─────  ─────────────────────  ────────────────────────  ─────────
 *     0    NLMSARXPredictor       nlms_arx_predictor.h      O(d)
 *     1    EWRLSARXPredictor      ewrls_arx_predictor.h     O(d²)   ← default
 *     2    HedgeEnsemblePredictor hedge_ensemble_predictor.h O(K)
 *     3    GHMMRegimePredictor    ghmm_regime_predictor.h   O(S²+Sd)
 *     4    EKFMLPPredictor        ekp_mlp_predictor.h       O(W²)
 *     5    KRLSALDPredictor       krls_ald_predictor.h      O(m²)
 *     6    OnlineGBTPredictor     online_gbt_predictor.h    O(T)
 *     7    OnlineGPPredictor      online_gp_predictor.h     O(W³/amortised)
 *
 * Build examples:
 *
 *   # EW-RLS-ARX (default)
 *   g++ -std=c++14 -O2 -DMODEL=1 \
 *       -I${SYSTEMC_HOME}/include -I${SYSTEMC_AMS_HOME}/include -Iinclude \
 *       src/main_online.cpp \
 *       -L${SYSTEMC_HOME}/lib-linux64     -lsystemc \
 *       -L${SYSTEMC_AMS_HOME}/lib-linux64 -lsystemc-ams \
 *       -o build/online_sim
 *
 *   # Online-GP
 *   g++ ... -DMODEL=7 ... -o build/online_sim
 *
 * Or use build.sh:
 *   bash build.sh online               # MODEL=1
 *   ONLINE_MODEL=7 bash build.sh online  # MODEL=7
 *
 * No ONNX Runtime needed for any backend.
 *****************************************************************************/

#include "csv_loader.h"
#include "feature_vector.h"
#include "ams_data_source.h"
#include "sink_tdf.h"

#include "online_estimator_tdf.h"

// ARX family
#include "nlms_arx_predictor.h"
#include "ewrls_arx_predictor.h"
// Ensemble / regime
#include "hedge_ensemble_predictor.h"
#include "ghmm_regime_predictor.h"

// Non-linear, non-ARX
#include "ekp_mlp_predictor.h"
#include "krls_ald_predictor.h"
#include "online_gbt_predictor.h"
#include "online_gp_predictor.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <iostream>
#include <memory>
#include <string>
#include <vector>

#ifndef MODEL
    #define MODEL 1   // EW-RLS-ARX — best accuracy/robustness trade-off
#endif

// ── backend selection ──────────────────────────────────────────────────────
#if   MODEL == 0
    using Predictor = NLMSARXPredictor;
#elif MODEL == 1
    using Predictor = EWRLSARXPredictor;
#elif MODEL == 2
    using Predictor = HedgeEnsemblePredictor;
#elif MODEL == 3
    using Predictor = GHMMRegimePredictor;
#elif MODEL == 4
    using Predictor = EKFMLPPredictor;
#elif MODEL == 5
    using Predictor = KRLSALDPredictor;
#elif MODEL == 6
    using Predictor = OnlineGBTPredictor;
#elif MODEL == 7
    using Predictor = OnlineGPPredictor;
#else
    #error "Unknown MODEL value. Valid range: 0–7"
#endif

// ── helper: construct the right predictor for the selected backend ─────────
static std::unique_ptr<Predictor> make_predictor()
{
#if   MODEL == 0
    // NLMS-ARX: lightest baseline, O(d) per tick
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*na*/           4,
        /*mu*/           0.5,
        /*norm_warmup*/  16));

#elif MODEL == 1
    // EW-RLS-ARX: fast convergence + seasonal forgetting, O(d²) per tick
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*na*/           4,
        /*lambda*/       0.999,
        /*delta*/        1e-2,
        /*norm_warmup*/  16));

#elif MODEL == 2
    // Hedge-Ensemble: persistence/daily/weekly/trend/hour-mean experts
    // daily_lag and weekly_lag MUST match your sampling rate:
    //   Tetuan 10-min → 144 ticks/day, 1008 ticks/week
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*eta*/          0.8,
        /*daily_lag*/    144,
        /*weekly_lag*/   1008,
        /*hour_sin_idx*/ 5,    // must match feature_vector.h ordering
        /*hour_cos_idx*/ 6));

#elif MODEL == 3
    // GHMM-Regime: online HMM with per-state linear ARX experts
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*num_states*/   3,
        /*na*/           3,
        /*mu_step*/      0.4,
        /*norm_warmup*/  24));

#elif MODEL == 4
    // EKF-MLP: single-hidden-layer MLP trained online via Extended Kalman Filter
    // W = H*(nu+1) + (H+1) weights; P is W×W → O(W²) per tick
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*hidden*/       8,
        /*P0*/           1.0,
        /*Rmeas*/        1.0,
        /*Qproc*/        1e-5,
        /*norm_warmup*/  16,
        /*seed*/         7u));

#elif MODEL == 5
    // KRLS-ALD: kernel RLS with sparsification; non-ARX, non-linear
    // gamma ≈ 0.5/num_features is a sensible starting point
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*gamma*/        0.05,
        /*nu (ALD thr)*/ 0.1,
        /*m_max*/        60,
        /*norm_warmup*/  16));

#elif MODEL == 6
    // Online-GBT: gradient-boosted regression stumps; non-ARX, non-linear
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*num_stumps*/   30,
        /*shrinkage*/    0.1,
        /*leaf_lr*/      0.05,
        /*norm_warmup*/  16,
        /*seed*/         12345u));

#elif MODEL == 7
    // Online-GP: sliding-window exact GP; non-ARX, yields predictive variance
    // Cholesky cost is O(W³) at each update — keep window small (≤200)
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*window*/       100,
        /*gamma*/        0.05,
        /*sigma_f*/      1.0,
        /*sigma_n*/      0.1,
        /*norm_warmup*/  16));
#endif
}

// ── sc_main ────────────────────────────────────────────────────────────────
int sc_main(int argc, char* argv[])
{
    // ── 1. paths / params ──────────────────────────────────────────────────
    const std::string csv_path =
        (argc > 1) ? argv[1] : "/home/albu/SAMpLE/00_preprocessing_data/Tetuan_Dataset/preprocessing_phase_output/test_set.csv";
    const std::string output_csv  =
        (argc > 2) ? argv[2] : "build/online_results.csv";

    const std::string target_col  = "zone1_power";
    const double      timestep_s  = 600.0;   // 10-minute Tetuan interval

    // Must match feature_vector.h ordering (kNumFeatures = 11)
    const std::vector<std::string> feature_names = {
        "temp_outdoor", "humidity",   "wind_speed", "solar_rad", "rainfall",
        "hour_sin",     "hour_cos",
        "dow_sin",      "dow_cos",
        "month_sin",    "month_cos"
    };

    // ── 2. load test set ───────────────────────────────────────────────────
    std::vector<TestSample> samples =
        CSVLoader::load(csv_path, feature_names, target_col);

    // ── 3. build modules ───────────────────────────────────────────────────
    AMS_DataSource source("source", samples, timestep_s);

    OnlineEstimatorTDF<Predictor> estimator(
        "estimator", make_predictor(), timestep_s);

    mlsim::Sink_TDF sink(
        "sink",
        output_csv,
        target_col,
        timestep_s,
        /*error_threshold*/ 0.0,
        /*debug_every*/     0,
        /*debug_verbose*/   false);

    // ── 4. signals ─────────────────────────────────────────────────────────
    sca_tdf::sca_signal<rfsim::FeatureVector> sig_features;
    sca_tdf::sca_signal<double>               sig_truth;
    sca_tdf::sca_signal<bool>                 sig_valid;
    sca_tdf::sca_signal<double>               sig_pred;
    sca_tdf::sca_signal<double>               sig_truth_out;
    sca_tdf::sca_signal<double>               sig_abserr;
    sca_tdf::sca_signal<bool>                 sig_ready;

    // ── 5. wiring ──────────────────────────────────────────────────────────
    source.features_out    (sig_features);
    source.ground_truth_out(sig_truth);
    source.valid_out       (sig_valid);

    estimator.features_in    (sig_features);
    estimator.ground_truth_in(sig_truth);
    estimator.valid_in       (sig_valid);
    estimator.prediction_out (sig_pred);
    estimator.ground_truth_out(sig_truth_out);
    estimator.abs_error_out  (sig_abserr);
    estimator.ready_out      (sig_ready);

    sink.prediction_in  (sig_pred);
    sink.ground_truth_in(sig_truth_out);
    sink.abs_error_in   (sig_abserr);
    sink.ready_in       (sig_ready);

    // ── 6. run ─────────────────────────────────────────────────────────────
    std::cout << "[main] online backend = "
              << estimator.predictor()->backend_name()
              << "  (MODEL=" << MODEL << ")\n"
              << "[main] input  = " << csv_path   << "\n"
              << "[main] output = " << output_csv << "\n";

    sc_core::sc_start();

    std::cout << "[main] predicted " << estimator.num_predicted()
              << " samples, warm-up ticks " << estimator.ticks_warmup() << "\n";

    return 0;
}