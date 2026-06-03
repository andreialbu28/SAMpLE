/******************************************************************************
 * @file    main_online.cpp
 * @brief   sc_main wiring an online predictor into the existing
 *          AMS_DataSource → OnlineEstimatorTDF<P> → Sink_TDF pipeline.
 *
 * Dataset : UCI Appliances Energy Consumption
 *           10-minute intervals, target = Appliances (Wh)
 *
 * Select the backend at compile time with -DMODEL=N (default: 1).
 *
 *   MODEL  Class                   Header                     Cost/tick
 *   ─────  ──────────────────────  ─────────────────────────  ─────────
 *     0    NLMSARXPredictor        nlms_arx_predictor.h       O(d)
 *     1    EWRLSARXPredictor       ewrls_arx_predictor.h      O(d²)  ← default
 *     2    HedgeEnsemblePredictor  hedge_ensemble_predictor.h O(K)
 *     3    GHMMRegimePredictor     ghmm_regime_predictor.h    O(S²+Sd)
 *     4    EKFMLPPredictor         ekp_mlp_predictor.h        O(W²)
 *     5    KRLSALDPredictor        krls_ald_predictor.h       O(m²)
 *     6    OnlineGBTPredictor      online_gbt_predictor.h     O(T)
 *     7    OnlineGPPredictor       online_gp_predictor.h      O(W³/amortised)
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
 *   bash build.sh online
 *   ONLINE_MODEL=7 bash build.sh online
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
// Non-linear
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
    #define MODEL 1   // EW-RLS-ARX default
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
    #error "Unknown MODEL value. Valid range: 0-7"
#endif

// ── dataset constants ──────────────────────────────────────────────────────
// 13 exogenous features from the UCI Appliances CSV.
// rv1/rv2 (random noise), lights/total_power (leakage), and raw integer
// temporal columns are excluded.  day_of_year_sin/cos are excluded because
// the 137-day dataset covers less than half a cycle.
// These names must exactly match the column headers in the CSV.
static const std::vector<std::string> kFeatureNames = {
    "T_out",            // outdoor temperature (°C)
    "RH_out",           // outdoor relative humidity (%)
    "Windspeed",        // wind speed (m/s)
    "Visibility",       // visibility (km)
    "Tdewpoint",        // dew point (°C)
    "Press_mm_hg",      // atmospheric pressure (mm Hg)
    "hour_sin",         // cyclical hour encoding — sin
    "hour_cos",         // cyclical hour encoding — cos
    "day_of_week_sin",  // cyclical day-of-week — sin
    "day_of_week_cos",  // cyclical day-of-week — cos
    "month_sin",        // cyclical month — sin
    "month_cos",        // cyclical month — cos
    "is_weekend"        // binary weekend flag
};

static const std::string kTargetCol  = "Appliances";
static const double      kTimestepS  = 600.0;   // 10-minute intervals

// ── make_predictor ─────────────────────────────────────────────────────────
static std::unique_ptr<Predictor> make_predictor()
{
    const int d = static_cast<int>(kFeatureNames.size());  // 13

#if   MODEL == 0
    // NLMS-ARX: lightest baseline, O(d) per tick
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ d,
        /*na*/           4,
        /*mu*/           0.5,
        /*norm_warmup*/  16));

#elif MODEL == 1
    // EW-RLS-ARX: fast convergence + forgetting, O(d²) per tick
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ d,
        /*na*/           4,
        /*lambda*/       0.999,
        /*delta*/        1e-2,
        /*norm_warmup*/  16));

#elif MODEL == 2
    // Hedge-Ensemble: persistence/daily/weekly/trend/hour-mean experts
    // UCI: 10-min → 144 ticks/day, 1008 ticks/week
    // hour_sin is index 6, hour_cos is index 7 in kFeatureNames (0-based)
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ d,
        /*eta*/          1.0,
        /*daily_lag*/    144,
        /*weekly_lag*/   1008,
        /*hour_sin_idx*/ 6,
        /*hour_cos_idx*/ 7));

#elif MODEL == 3
    // GHMM-Regime: online HMM with per-state linear ARX experts
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ d,
        /*num_states*/   3,
        /*na*/           3,
        /*mu_step*/      0.4,
        /*norm_warmup*/  24));

#elif MODEL == 4
    // EKF-MLP: single-hidden-layer MLP trained via Extended Kalman Filter
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ d,
        /*hidden*/       8,
        /*P0*/           1.0,
        /*Rmeas*/        1.0,
        /*Qproc*/        1e-5,
        /*norm_warmup*/  16,
        /*seed*/         7u));

#elif MODEL == 5
    // KRLS-ALD: kernel RLS with sparsification
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ d,
        /*gamma*/        0.05,
        /*nu (ALD thr)*/ 0.1,
        /*m_max*/        60,
        /*norm_warmup*/  16));

#elif MODEL == 6
    // Online-GBT: gradient-boosted regression stumps
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ d,
        /*num_stumps*/   30,
        /*shrinkage*/    0.1,
        /*leaf_lr*/      0.05,
        /*norm_warmup*/  16,
        /*seed*/         12345u));

#elif MODEL == 7
    // Online-GP: sliding-window exact GP
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ d,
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
    // ── 1. paths ───────────────────────────────────────────────────────────
    const std::string csv_path =
        (argc > 1) ? argv[1]
                   : "/home/albu/SAMpLE/00_preprocessing_data/"
                     "UCI_appliances_Dataset/preprocessing_phase_output/"
                     "test_set.csv";

    const std::string output_csv =
        (argc > 2) ? argv[2] : "build/online_results.csv";

    // ── 2. load test set ───────────────────────────────────────────────────
    std::vector<TestSample> samples =
        CSVLoader::load(csv_path, kFeatureNames, kTargetCol);

    // ── 3. build modules ───────────────────────────────────────────────────
    AMS_DataSource source("source", samples, kTimestepS);

    OnlineEstimatorTDF<Predictor> estimator(
        "estimator", make_predictor(), kTimestepS);

    mlsim::Sink_TDF sink(
        "sink",
        output_csv,
        kTargetCol,
        kTimestepS,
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

    estimator.features_in     (sig_features);
    estimator.ground_truth_in (sig_truth);
    estimator.valid_in        (sig_valid);
    estimator.prediction_out  (sig_pred);
    estimator.ground_truth_out(sig_truth_out);
    estimator.abs_error_out   (sig_abserr);
    estimator.ready_out       (sig_ready);

    sink.prediction_in  (sig_pred);
    sink.ground_truth_in(sig_truth_out);
    sink.abs_error_in   (sig_abserr);
    sink.ready_in       (sig_ready);

    // ── 6. run ─────────────────────────────────────────────────────────────
    std::cout << "\n"
              << "=========================================================\n"
              << "  UCI Appliances — Online Forecasting\n"
              << "=========================================================\n"
              << "  Backend  : " << estimator.predictor()->backend_name()
              << "  (MODEL=" << MODEL << ")\n"
              << "  Target   : " << kTargetCol  << "\n"
              << "  Features : " << kFeatureNames.size() << "\n"
              << "  Timestep : " << kTimestepS  << " s\n"
              << "  Input    : " << csv_path    << "\n"
              << "  Output   : " << output_csv  << "\n"
              << "=========================================================\n\n";

    sc_core::sc_start();

    std::cout << "[main] predicted " << estimator.num_predicted()
              << " samples, warm-up ticks " << estimator.ticks_warmup()
              << "\n";

    return 0;
}