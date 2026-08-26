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
 * Config-driven via config_online.json (argv[1], default = "config_online.json").
 * Forecast horizon controlled by the "forecast" block in the JSON.
 *
 * Build:
 *   bash build.sh online                     # MODEL=1
 *   ONLINE_MODEL=2 bash build.sh online      # MODEL=2 (Hedge)
 *
 * Run:
 *   ./build/online_sim                       # reads config_online.json
 *   ./build/online_sim config_online.json
 *   ./build/online_sim my_config.json
 *
 * No ONNX Runtime needed for any backend.
 *****************************************************************************/

#include "csv_loader.h"
#include "feature_vector.h"
#include "ams_data_source.h"
#include "sink_tdf.h"
#include "online_estimator_tdf.h"
#include "online_config.h"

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

// ── backend type alias ─────────────────────────────────────────────────────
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

// ── predictor factory ──────────────────────────────────────────────────────
static std::unique_ptr<Predictor> make_predictor()
{
#if MODEL == 0
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*na*/           4,
        /*mu*/           0.5,
        /*norm_warmup*/  16));

#elif MODEL == 1
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*na*/           4,
        /*lambda*/       0.999,
        /*delta*/        1e-2,
        /*norm_warmup*/  16));

#elif MODEL == 2
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*eta*/          0.8,
        /*daily_lag*/    144,
        /*weekly_lag*/   1008,
        /*hour_sin_idx*/ 5,
        /*hour_cos_idx*/ 6));

#elif MODEL == 3
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*num_states*/   3,
        /*na*/           3,
        /*mu_step*/      0.4,
        /*norm_warmup*/  24));

#elif MODEL == 4
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*hidden*/       8,
        /*P0*/           1.0,
        /*Rmeas*/        1.0,
        /*Qproc*/        1e-5,
        /*norm_warmup*/  16,
        /*seed*/         7u));

#elif MODEL == 5
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*gamma*/        0.05,
        /*nu (ALD thr)*/ 0.1,
        /*m_max*/        60,
        /*norm_warmup*/  16));

#elif MODEL == 6
    return std::unique_ptr<Predictor>(new Predictor(
        /*num_features*/ rfsim::kNumFeatures,
        /*num_stumps*/   30,
        /*shrinkage*/    0.1,
        /*leaf_lr*/      0.05,
        /*norm_warmup*/  16,
        /*seed*/         12345u));

#elif MODEL == 7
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
    // ── 1. load config ─────────────────────────────────────────────────────
    const std::string cfg_path =
        (argc > 1) ? argv[1] : "config_online.json";

    OnlineCfg cfg;
    try {
        cfg = OnlineConfigLoader::load(cfg_path);
    } catch (const std::exception& e) {
        std::cerr << "[main] FATAL: " << e.what() << "\n";
        return 1;
    }

    // Feature names must match feature_vector.h ordering (kNumFeatures = 11)
    const std::vector<std::string> feature_names = {
        "temp_outdoor", "humidity",   "wind_speed", "solar_rad", "rainfall",
        "hour_sin",     "hour_cos",
        "dow_sin",      "dow_cos",
        "month_sin",    "month_cos"
    };

    // ── 2. print startup banner ────────────────────────────────────────────
    std::cout << "════════════════════════════════════════════════════════\n"
              << "  Online ML Testbench  (MODEL=" << MODEL << " — "
              << make_predictor()->backend_name() << ")\n"
              << "════════════════════════════════════════════════════════\n"
              << "[Config]  " << cfg_path                          << "\n"
              << "[Input]   " << cfg.input_csv                     << "\n"
              << "[Output]  " << cfg.output_csv                    << "\n"
              << "[Target]  " << cfg.target_col                    << "\n"
              << "[Period]  " << cfg.timestep_sec << " s\n";
    if (cfg.forecast.enabled)
        std::cout << "[Forecast] horizon=" << cfg.forecast.horizon_steps
                  << " steps  weekly_lag=" << cfg.forecast.weekly_lag
                  << "  mode=" << cfg.forecast.feature_mode << "\n";
    else
        std::cout << "[Forecast] disabled\n";
    std::cout << "════════════════════════════════════════════════════════\n";

    // ── 3. load test set ───────────────────────────────────────────────────
    std::vector<TestSample> samples;
    try {
        samples = CSVLoader::load(cfg.input_csv, feature_names, cfg.target_col);
    } catch (const std::exception& e) {
        std::cerr << "[main] FATAL: cannot load CSV — " << e.what() << "\n";
        return 1;
    }
    if (samples.empty()) {
        std::cerr << "[main] FATAL: CSV loaded 0 samples\n";
        return 1;
    }
    std::cout << "[main] loaded " << samples.size() << " test samples\n";

    // ── 4. instantiate modules ─────────────────────────────────────────────
    AMS_DataSource source(
        "source",
        std::move(samples),
        cfg.timestep_sec,
        cfg.forecast);                          // forecast config passed here

    OnlineEstimatorTDF<Predictor> estimator(
        "estimator", make_predictor(), cfg.timestep_sec);

    mlsim::Sink_TDF sink(
        "sink",
        cfg.output_csv,
        cfg.target_col,
        cfg.timestep_sec,
        /*error_threshold*/ 0.0,
        /*debug_every*/     0,
        /*debug_verbose*/   false);

    // ── 5. signals ─────────────────────────────────────────────────────────
    sca_tdf::sca_signal<rfsim::FeatureVector> sig_features;
    sca_tdf::sca_signal<double>               sig_truth;
    sca_tdf::sca_signal<double>               sig_truth_out;
    sca_tdf::sca_signal<double>               sig_pred;
    sca_tdf::sca_signal<double>               sig_abserr;
    sca_tdf::sca_signal<bool>                 sig_valid;
    sca_tdf::sca_signal<bool>                 sig_ready;
    sca_tdf::sca_signal<bool>                 sig_fc_src;  // source → estimator
    sca_tdf::sca_signal<bool>                 sig_fc_est;  // estimator → sink

    // ── 6. wiring ──────────────────────────────────────────────────────────
    source.features_out    (sig_features);
    source.ground_truth_out(sig_truth);
    source.valid_out       (sig_valid);
    source.is_forecast_out (sig_fc_src);        // NEW

    estimator.features_in    (sig_features);
    estimator.ground_truth_in(sig_truth);
    estimator.valid_in       (sig_valid);
    estimator.is_forecast_in (sig_fc_src);      // NEW
    estimator.prediction_out (sig_pred);
    estimator.ground_truth_out(sig_truth_out);
    estimator.abs_error_out  (sig_abserr);
    estimator.ready_out      (sig_ready);
    estimator.is_forecast_out(sig_fc_est);      // NEW

    sink.prediction_in  (sig_pred);
    sink.ground_truth_in(sig_truth_out);
    sink.abs_error_in   (sig_abserr);
    sink.ready_in       (sig_ready);
    sink.is_forecast_in (sig_fc_est);           // NEW

    // ── 7. run ─────────────────────────────────────────────────────────────
    sc_core::sc_start();

    std::cout << "\n[main] ── simulation complete ────────────────────────\n"
              << "[main] backend        : "
              << estimator.predictor()->backend_name() << "\n"
              << "[main] test predicted : " << estimator.num_predicted()  << "\n"
              << "[main] forecast steps : " << estimator.num_forecast()   << "\n"
              << "[main] warm-up ticks  : " << estimator.ticks_warmup()   << "\n"
              << "[main] output CSV     : " << cfg.output_csv             << "\n";

    if (cfg.forecast.enabled && estimator.num_forecast() > 0)
        std::cout << "[main] plot           : "
                  << "python3 scripts/plot_online.py " << cfg.output_csv  << "\n";

    return 0;
}